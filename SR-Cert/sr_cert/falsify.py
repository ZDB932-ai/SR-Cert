"""Certified LP falsification under the error tolerance.

For a candidate linear structure f_c(x) = c_0 + sum_{j=1}^K c_j t_j(x) (nonlinear parameters fixed)
with tolerance:
  tau_i(c) = d_i + u_in * sum_k |sum_j c_j D_{k,ij}| + sum_j |c_j| Ew_{ij}
             + 2*(K+1)*u_w * (|c_0| + sum_j |c_j| |V_{ij}|),
where d_i = base_tau(y_i) + TINY. By the triangle inequality, an exact outer relaxation is:
  tau_i(c) <= d_i + M_{i0} |c_0| + sum_{j=1}^K M_{ij} |c_j|,
with M_{i0} = 2*(K+1)*u_w and M_{ij} = Ew_{ij} + u_in * sum_k |D_{k,ij}| + 2*(K+1)*u_w * |V_{ij}|.

`prove_infeasible_orthants`:
   Splits R^{K+1} into 2^{K+1} closed orthants c_j = s_j a_j (a >= 0, s in {-1,+1}^{K+1})
   without any preset coefficient box. In each orthant, feasibility is G a <= h, a >= 0 where
   G = [A S - M; -A S - M], h = [y + d; -y + d]. Infeasibility is certified independently of
   the LP solver via exact Farkas verification: lambda >= 0 with outward-bounded double-double
   inner products satisfying lower(G^T lambda) >= 0 and upper(h^T lambda) < 0.
"""
import itertools
import numpy as np
from scipy.optimize import linprog
from .errorbound import ErrorSpec, TINY, U64, dd_dot_bounds


def envelopes(V: np.ndarray, E: tuple, y: np.ndarray, spec: ErrorSpec, include_intercept: bool = True,
                 outward: bool = True):
    """Build exact outer-relaxation design matrix A, tolerance envelope M, and base vector d.

    When `outward=True` (default for certified falsification), pads `M` and `d` strictly upward
    by a conservative float64 rounding margin so the verified relaxation is guaranteed to be a
    superset of the exact real-arithmetic feasible region.
    """
    Ew, D, u_scale = E
    n, K = V.shape
    eval_factor = 2.0 * (K + 1) * spec.u_w
    sens = sum(np.abs(Dk) for Dk in D.values()) if D else 0.0
    M_terms = Ew + u_scale * sens + eval_factor * np.abs(V)
    d = spec.base_tau(y) + TINY
    if outward:

        pad_m = 1.0 + (len(D) + 16) * U64
        pad_d = 1.0 + 16 * U64
        M_terms = np.nextafter(M_terms * pad_m + 8.0 * TINY, np.inf)
        d = np.nextafter(d * pad_d + 8.0 * TINY, np.inf)
        eval_factor = float(np.nextafter(eval_factor * pad_d + 8.0 * TINY, np.inf))
    if include_intercept:
        A = np.column_stack([np.ones(n, dtype=float), V])
        M = np.column_stack([np.full(n, eval_factor, dtype=float), M_terms])
    else:
        A = V.copy()
        M = M_terms
    return A, M, d


def verify_farkas_orthant(
    A: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    signs: tuple,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> dict:
    """Rounding-safe Farkas verification for {a >= 0 : G a <= h} = empty in original units.

    Here G = [A S - M; -A S - M], h = [y + d; -y + d], lambda = [alpha; beta] >= 0.
    Sufficiency (valid for ALL unbounded a >= 0, with zero stationarity-error loophole):
      alpha >= 0, beta >= 0,
      lower((G^T lambda)_j) >= 0  for every j = 0..p-1,
      upper(h^T lambda) < 0.
    """
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if alpha.size != len(y) or beta.size != len(y):
        return {"valid": False, "reason": "multiplier shape mismatch"}
    if not (np.isfinite(alpha).all() and np.isfinite(beta).all()):
        return {"valid": False, "reason": "non-finite multiplier"}
    if float(np.min(alpha)) < 0.0 or float(np.min(beta)) < 0.0:
        return {"valid": False, "reason": "negative multiplier"}
    if float(np.sum(alpha) + np.sum(beta)) <= 0.0:
        return {"valid": False, "reason": "zero multiplier"}

    s = np.asarray(signs, dtype=float)
    lam_stacked = np.concatenate([alpha, beta])


    h_up = np.nextafter(y + d, np.inf)
    h_lo = np.nextafter(-y + d, np.inf)
    _, h_hi = dd_dot_bounds(lam_stacked, np.concatenate([h_up, h_lo]))
    if not (h_hi < 0.0):
        return {"valid": False, "reason": f"h^T lambda upper bound not negative ({h_hi:.3e})", "h_upper": h_hi}


    min_g_lo = float("inf")
    for j in range(A.shape[1]):
        col_up = np.nextafter(s[j] * A[:, j] - M[:, j], -np.inf)
        col_lo = np.nextafter(-s[j] * A[:, j] - M[:, j], -np.inf)
        g_lo, _ = dd_dot_bounds(lam_stacked, np.concatenate([col_up, col_lo]))
        min_g_lo = min(min_g_lo, g_lo)
        if g_lo < 0.0:
            return {
                "valid": False,
                "reason": f"stationarity bound negative at col {j} ({g_lo:.3e})",
                "min_g_lower": min_g_lo,
                "h_upper": h_hi,
            }

    return {"valid": True, "min_g_lower": float(min_g_lo), "h_upper": float(h_hi)}


def _solve_strict_dual(A: np.ndarray, M: np.ndarray, y: np.ndarray, d: np.ndarray, signs: tuple,
                       row_w: np.ndarray, col_scale: np.ndarray):
    """Fallback direct dual LP seeking lambda >= 0 with G^T lambda >= eps and h^T lambda < 0."""
    n, p = A.shape
    s = np.asarray(signs, dtype=float)
    G_up = (A * s[None, :] - M) * row_w[:, None] * col_scale[None, :]
    G_lo = (-A * s[None, :] - M) * row_w[:, None] * col_scale[None, :]
    h_up = (y + d) * row_w
    h_lo = (-y + d) * row_w


    G_T = np.vstack([G_up, G_lo]).T
    c_obj = np.concatenate([h_up, h_lo])
    A_ub = np.vstack([-G_T, np.ones((1, 2 * n), dtype=float)])
    b_ub = np.concatenate([-np.full(p, 1e-9, dtype=float), [1.0]])
    res = linprog(
        c_obj,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=[(0.0, None)] * (2 * n),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10, "time_limit": 2.0},
    )
    if res.status != 0 or res.x is None or res.fun >= 0.0:
        return None
    x = np.maximum(res.x, 0.0)
    return x[:n] * row_w, x[n:] * row_w


def prove_infeasible_orthants(
    V: np.ndarray,
    E: tuple,
    y: np.ndarray,
    spec: ErrorSpec,
    *,
    include_intercept: bool = True,
    max_terms: int = 6,
    deadline: float = None,
) -> dict:
    """box-free orthant outer-relaxation LP falsification with exact Farkas verification.

    Checks all 2^{K+1} closed orthants (including intercept c0 sign; 2^K when include_intercept=False).
    Every orthant must be strictly infeasible AND pass rounding-safe Farkas verification in original units.
    """
    n, K = V.shape
    if K > max_terms:
        return {"proved": False, "reason": f"K={K} exceeds {max_terms}", "orthants_checked": 0}
    A, M, d = envelopes(V, E, y, spec, include_intercept=include_intercept)
    if not all(np.isfinite(a).all() for a in (A, M, d, y)):
        return {"proved": False, "reason": "error bound unavailable", "orthants_checked": 0}
    p = A.shape[1]


    row_w = 1.0 / np.maximum(d + M.sum(axis=1) + 1e-15 * np.abs(y), 1e-300)
    wA = A * row_w[:, None]
    wM = M * row_w[:, None]
    wy = y * row_w
    wd = d * row_w
    col_mag = np.maximum(np.max(np.abs(wA) + wM, axis=0), 1e-300)
    col_scale = 1.0 / col_mag
    wAs = wA * col_scale[None, :]
    wMs = wM * col_scale[None, :]
    ones = np.ones((n, 1), dtype=float)


    wMs_solve = wMs + 1e-8 * (np.abs(wAs) + wMs)
    cost = np.r_[np.zeros(p), 1.0]
    bounds = [(0.0, None)] * (p + 1)
    b_ub = np.r_[wy + wd, -wy + wd]

    n_proved = 0
    min_slack = float("inf")
    worst_h_upper = -float("inf")
    min_g_lower = float("inf")
    certificates = []

    import time
    for signs in itertools.product((-1.0, 1.0), repeat=p):
        if deadline is not None and time.monotonic() >= deadline:
            return {"proved": False, "reason": "timeout", "orthants_checked": n_proved}
        s = np.asarray(signs, dtype=float)
        A_up = np.hstack([wAs * s[None, :] - wMs_solve, -ones])
        A_lo = np.hstack([-wAs * s[None, :] - wMs_solve, -ones])
        A_ub = np.vstack([A_up, A_lo])

        res = linprog(
            cost,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10, "time_limit": 2.0},
        )
        if res.status != 0 or res.x is None:
            return {"proved": False, "reason": f"lp status {res.status}", "orthants_checked": n_proved + 1}
        t_star = float(res.fun)
        min_slack = min(min_slack, t_star)
        if t_star <= 1e-11:
            return {
                "proved": False,
                "reason": "outer relaxation feasible",
                "orthants_checked": n_proved + 1,
                "feasible_orthant": signs,
                "min_slack": min_slack,
            }

        marg = getattr(getattr(res, "ineqlin", None), "marginals", None)
        chk = {"valid": False, "reason": "no dual marginals"}
        if marg is not None:
            u_dual = np.maximum(-np.asarray(marg, dtype=float), 0.0)
            alpha = u_dual[:n] * row_w
            beta = u_dual[n : 2 * n] * row_w
            chk = verify_farkas_orthant(A, M, y, d, signs, alpha, beta)

        if not chk["valid"]:

            dual = _solve_strict_dual(A, M, y, d, signs, row_w, col_scale)
            if dual is not None:
                alpha, beta = dual
                chk = verify_farkas_orthant(A, M, y, d, signs, alpha, beta)

        if not chk["valid"]:
            return {
                "proved": False,
                "reason": f"farkas verification failed: {chk.get('reason')}",
                "orthants_checked": n_proved + 1,
            }
        worst_h_upper = max(worst_h_upper, chk["h_upper"])
        min_g_lower = min(min_g_lower, chk["min_g_lower"])
        indices = np.flatnonzero((alpha != 0.0) | (beta != 0.0))
        certificates.append({"signs": list(signs), "rows": indices.tolist(),
                             "alpha": alpha[indices].tolist(), "beta": beta[indices].tolist()})
        n_proved += 1

    return {
        "proved": True,
        "orthants_checked": n_proved,
        "min_slack": float(min_slack),
        "worst_h_upper": float(worst_h_upper),
        "min_g_lower": float(min_g_lower),
        "include_intercept": include_intercept,
        "orthants": certificates,
    }
