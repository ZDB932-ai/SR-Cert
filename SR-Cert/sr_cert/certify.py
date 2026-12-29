"""Pointwise verification, minimal fitted witnesses and predictive agreement."""

import functools
import itertools
import re

import numpy as np
import sympy as sp
from scipy.optimize import linprog, least_squares

from .errorbound import ErrorSpec, TINY, U64, bound, input_envelope, propagated_error, interval_consistent_expr, resid, tau as expr_tau
from .probes import probes
from .falsify import prove_infeasible_orthants
from .vocab import NP_MODULES, make_term, parse_sympy

RULE_VERSION = "v5.7.1"
SAME = 1e-10
OVERLAP = 0.5


@functools.lru_cache(maxsize=4096)
def _cached_term(expr: str, features: tuple, lower=None, upper=None):
    params = tuple(k for k in ("k1", "k2") if re.search(rf"\b{k}\b", expr))
    return make_term(expr, list(features), params=params, lower=lower, upper=upper)


def terms_of(task, s):
    feats = tuple(task.features)
    lower = s.get("lower", [None]*len(s["terms"]))
    upper = s.get("upper", [None]*len(s["terms"]))
    return [_cached_term(e, feats, tuple(lo) if lo is not None else None,
                         tuple(hi) if hi is not None else None)
            for e, lo, hi in zip(s["terms"], lower, upper)]


def _family_key(transform, terms):
    return transform, tuple(sorted((t.expr, tuple(t.lower), tuple(t.upper)) for t in terms))


_CACHE = {}


def clear_caches():
    """Release per-task array caches to prevent cross-task id() aliasing and worker RAM growth."""
    _ROWS.clear()
    _CACHE.clear()


def _term_columns(t, p, X, u_in, dx_abs=0.0, u_w=U64):
    """Values, evaluation error, and input sensitivities of one term, cached per (term, params, all array-ids)."""
    x0 = next(iter(X.values()))
    key = (t.expr, p, tuple(id(X[k]) for k in sorted(X)), len(x0), u_in, dx_abs, u_w)
    if key in _CACHE:
        return _CACHE[key]
    if len(_CACHE) >= 512:
        _CACHE.clear()
    n = len(x0)
    try:
        e, syms = parse_sympy(t.render(p), list(X.keys()))
        v, err = bound(e, X, 0.0, u_w)
        D, remainder = input_envelope(e, X, u_in, dx_abs)
        err = err + remainder
    except Exception:
        nan = np.full(n, np.nan)
        out = (nan, nan, {k: nan for k in X})
        _CACHE[key] = out
        return out
    out = (np.broadcast_to(np.asarray(v, float), (n,)), np.broadcast_to(np.asarray(err, float), (n,)), D)
    _CACHE[key] = out
    return out


def term_errors(terms, params, X, spec_or_uin):
    """Per term: values, evaluation error plus input remainder, and signed input sensitivities.

    Supports passing either an `ErrorSpec` (preferred) or a legacy float `u_in` for backward compatibility.
    Note: when an ErrorSpec is passed, D[k] already carries `(u_in*|x_k| + dx_abs) * dt/dx_k` and the
    third tuple element is `1.0`; when a legacy float `u_in` is passed, D[k] carries `x_k * dt/dx_k`
    scaled by `u_in` if `u_in > 0` (third element `1.0`). Either way `u_scale * sum_k |D[k] @ c[1:]|`
    is the linear input contribution; the nonnegative remainder is included in Ew.
    """
    if isinstance(spec_or_uin, ErrorSpec):
        u_in = spec_or_uin.eff_u_in
        dx_abs = spec_or_uin.noise_x_abs
        u_w = spec_or_uin.u_w
    else:
        u_in = float(spec_or_uin)
        dx_abs = 0.0
        u_w = U64
    if not terms:
        empty = np.empty((len(next(iter(X.values()))), 0))
        return empty, (empty.copy(), {}, 1.0)
    cols = [_term_columns(t, tuple(p), X, u_in, dx_abs=dx_abs, u_w=u_w) for t, p in zip(terms, params)]
    D = {k: np.column_stack([c[2][k] for c in cols]) for k in X} if (u_in > 0.0 or dx_abs > 0.0) else {}

    return np.column_stack([c[0] for c in cols]), (np.column_stack([c[1] for c in cols]), D, 1.0)


def finite(V, E):
    Ew, D, _ = E
    return np.isfinite(V).all() and np.isfinite(Ew).all() and all(np.isfinite(Dk).all() for Dk in D.values())


def tolerance(V, E, c, base, u_w=U64):
    """E = (Ew, D, u_scale) from term_errors."""
    Ew, D, u_scale = E
    K = V.shape[1]
    sens = sum(np.abs(Dk @ c[1:]) for Dk in D.values()) if D else 0.0
    return (
        base
        + u_scale * sens
        + Ew @ np.abs(c[1:])
        + 2.0 * (K + 1) * u_w * (abs(c[0]) + np.abs(V * c[1:]).sum(1))
        + TINY
    )


def _floor(tau):
    """Tolerances as solver weights, floored so that underflow rows stay finite."""
    pos = tau[tau > 0]
    ref = float(np.median(pos)) if len(pos) else 1.0
    if ref < 1e-290:


        ref = float(pos.max())
    return np.maximum(tau, 1e-12 * ref)


def rho_at(A, V, E, y, c, base, u_w=U64):
    r = np.abs(resid(A, c, y))
    t = tolerance(V, E, c, base, u_w=u_w)
    ratios = np.divide(r, t, out=np.where(r > 0, np.inf, 0.0), where=t > 0)
    return float(np.max(ratios)), ratios


def _lstsq(A, b):
    s = np.abs(A).max(0)
    s[~(s > 0) | ~np.isfinite(s)] = 1.0
    return np.linalg.lstsq(A / s, b, rcond=None)[0] / s


def _weighted_system(A, b, tau):
    """Normalize columns before applying row weights, preserving the objective."""
    columns = np.abs(A).max(0)
    columns[columns == 0] = 1.0
    tau_scale = float(np.min(tau))
    weights = tau_scale / tau
    return (A / columns) * weights[:, None], b * weights, columns, tau_scale


def _weighted_lstsq(A, b, tau):
    B, rhs, columns, _ = _weighted_system(A, b, tau)
    return _lstsq(B, rhs) / columns


def _cheb(A, r, tau):
    """delta minimising max |r + A delta| / tau (r = A c - y)."""
    B, b, columns, tau_scale = _weighted_system(A, r, tau)
    s = np.abs(B).max(0)
    s[s == 0] = 1.0
    Bs = B / s

    residual_scale = max(float(np.abs(b).max()), tau_scale)
    b = b / residual_scale
    m, p = Bs.shape
    lim = float(np.abs(b).max()) + tau_scale / residual_scale
    res = linprog(
        np.r_[np.zeros(p), 1.0],
        A_ub=np.block([[Bs, -np.ones((m, 1))], [-Bs, -np.ones((m, 1))]]),
        b_ub=np.r_[-b, b],
        bounds=[(-1e3 * lim, 1e3 * lim)] * p + [(0.0, None)],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10,
                 "time_limit": 2.0},
    )
    return (res.x[:p] * residual_scale / s) / columns if res.status == 0 and res.x is not None else np.zeros(p)


def _min_rho(V, E, y, intercept, base, u_w=U64):
    A_full = np.column_stack([np.ones(len(y)), V])
    keep = np.arange(A_full.shape[1]) if intercept else np.arange(1, A_full.shape[1])
    A = A_full[:, keep]

    def full(z):
        c = np.zeros(A_full.shape[1])
        c[keep] = z
        return c

    z = _lstsq(A, y)
    for _ in range(3):
        z = z - _lstsq(A, resid(A, z, y))
    r0, rat0 = rho_at(A_full, V, E, y, full(z), base, u_w=u_w)
    best = (r0, z, rat0)
    for _ in range(3):
        weights_tau = _floor(tolerance(V, E, full(z), base, u_w=u_w))
        z = z - _weighted_lstsq(A, resid(A, z, y), weights_tau)
        r, rat = rho_at(A_full, V, E, y, full(z), base, u_w=u_w)
        if r < best[0]:
            best = (r, z, rat)
    z = best[1]
    for _ in range(10):
        z2 = z + _cheb(A, resid(A, z, y), _floor(tolerance(V, E, full(z), base, u_w=u_w)))
        r, rat = rho_at(A_full, V, E, y, full(z2), base, u_w=u_w)
        if r >= 0.99 * best[0]:
            if r < best[0]:
                best = (r, z2, rat)
            break
        best, z = (r, z2, rat), z2
    return best[0], full(best[1]), best[2]


def min_rho(V, E, y, base, u_w=U64):
    """Search for a consistent witness, preferring a zero intercept when found."""
    with np.errstate(all="ignore"):
        b = _min_rho(V, E, y, False, base, u_w=u_w)
        if b[0] <= 1.0:
            return b
        a = _min_rho(V, E, y, True, base, u_w=u_w)
        return a if a[0] <= b[0] else b


def basis(s):
    """Basis set for inclusion-minimality: the candidate's terms plus "1" when it has a nonzero intercept.

    Fixed expressions carry "1" in their term list when they come from a fit with a nonzero intercept.
    """
    terms = set(s["terms"])
    if not s.get("fixed") and "coef" in s and s["coef"][0] != 0.0:
        terms.add("1")
    return frozenset(terms)


def model(task):
    """Return ErrorSpec for `task` (replaces legacy (m, u_y) pair via ErrorSpec.from_task)."""
    return ErrorSpec.from_task(task)


_ROWS = {}


def rows_view(task, rows):
    """One dict of row-subset arrays per (task name, array identities, exact row bytes)."""
    rows_arr = np.asarray(rows, dtype=np.int64)
    key = (getattr(task, "name", ""), id(task.y), tuple(id(task.X[k]) for k in sorted(task.X)), rows_arr.tobytes())
    if key not in _ROWS:
        if len(_ROWS) > 8:
            _ROWS.clear()
            _CACHE.clear()
        _ROWS[key] = ({k: v[rows_arr] for k, v in task.X.items()}, task.y[rows_arr])
    return _ROWS[key]


def _witness_rows(task, X, y, rows, ratios, k: int = 5):
    if ratios is None or len(ratios) == 0:
        return []
    safe = np.where(np.isfinite(ratios), ratios, np.inf)
    idx = np.argsort(-safe)[:k]
    return [
        {"row": int(rows[i]), "rho_i": float(ratios[i]), "y": float(y[i]), **{f: float(X[f][i]) for f in task.features}}
        for i in idx
    ]


def check(task, terms, params, rows, spec: ErrorSpec = None, include_witness: bool = False,
          prove_falsification: bool = False, intercept=None):
    X, y = rows_view(task, rows)
    params = [tuple(np.clip(np.asarray(p, float), t.lower, t.upper)) for t, p in zip(terms, params)]
    bounds = {"lower": [list(t.lower) for t in terms], "upper": [list(t.upper) for t in terms]}
    spec = spec or ErrorSpec.from_task(task)
    base = spec.base_tau(y)
    V, E = term_errors(terms, params, X, spec)
    if not finite(V, E):
        return {**bounds, "rho": float("inf"), "params": [list(p) for p in params],
                "feasibility": "unresolved", "reason": "error bound unavailable"}
    fit = (lambda V, E: min_rho(V, E, y, base, u_w=spec.u_w)) if intercept is None else (
        lambda V, E: _min_rho(V, E, y, bool(intercept), base, u_w=spec.u_w))
    rho, c, ratios = fit(V, E)
    sizes = [len(t.params) for t in terms]
    if sum(sizes) and rho > 1.0:
        def unpack(q):
            out, i = [], 0
            for s in sizes:
                out.append(tuple(q[i : i + s]))
                i += s
            return out

        weights_tau = _floor(tolerance(V, E, c, base, u_w=spec.u_w))

        def res(q):
            Vq = np.column_stack([t.value(X, p) for t, p in zip(terms, unpack(q))])
            if not np.isfinite(Vq).all():
                return np.full(len(y), 1e6)
            A = np.column_stack([np.ones(len(y)), Vq])
            return resid(A, _weighted_lstsq(A, y, weights_tau), y) / weights_tau

        try:
            lb = np.array([v for t in terms for v in t.lower], float)
            ub = np.array([v for t in terms for v in t.upper], float)
            q0 = np.array([v for p in params for v in p], float)
            q0 = np.clip(q0, np.where(np.isfinite(lb), lb + 1e-12, lb), np.where(np.isfinite(ub), ub - 1e-12, ub))
            q = least_squares(
                res,
                q0,
                bounds=(lb, ub),
                xtol=1e-15,
                ftol=1e-15,
                gtol=1e-15,
                max_nfev=200,
            ).x
            Vq, Eq = term_errors(terms, unpack(q), X, spec)
            if finite(Vq, Eq):
                r2, c2, rat2 = fit(Vq, Eq)
                if r2 < rho:
                    rho, c, params, V, E, ratios = r2, c2, unpack(q), Vq, Eq, rat2
        except Exception:
            pass

    out = {**bounds, "rho": float(rho), "coef": [float(v) for v in c], "params": [list(map(float, p)) for p in params],
           "feasibility": "consistent_witness" if rho <= 1.0 else "unresolved"}
    if include_witness:
        out["witness"] = _witness_rows(task, X, y, rows, ratios)
    if prove_falsification and sum(sizes) == 0 and rho > 1.0:
        out["farkas"] = prove_infeasible_orthants(V, E, y, spec, include_intercept=intercept is not False)
        out["proved_infeasible"] = bool(out["farkas"].get("proved", False))
        if out["proved_infeasible"]:
            out["feasibility"] = "proved_infeasible"
    return out


def check_fixed_expr(
    task,
    expr_str: str,
    rows: np.ndarray,
    *,
    transform_name: str = "fixed",
    structure_terms=None,
    spec: ErrorSpec = None,
    include_witness: bool = True,
    check_interval: bool = False,
) -> dict:
    """Evaluate a FIXED expression in original (x, y) space using exact running error analysis (`errorbound.tau`).

    Never fits an extra outer slope or intercept — essential for judging M4 inverted expressions
    and M5 polished expressions faithfully.
    """
    X, y = rows_view(task, rows)
    spec = spec or ErrorSpec.from_task(task)
    try:
        e, _ = parse_sympy(expr_str, task.features, evaluate=False)
        v, t = expr_tau(e, X, spec, y=y)
        v = np.broadcast_to(np.asarray(v, float), (len(y),))
        t = np.broadcast_to(np.asarray(t, float), (len(y),))
        if not (np.isfinite(v).all() and np.isfinite(t).all()):
            return {
                "fixed": True,
                "formula": expr_str,
                "transform": transform_name,
                "terms": list(structure_terms) if structure_terms is not None else [expr_str],
                "sources": [f"transform:{transform_name}"],
                "params": [[]],
                "coef": [0.0, 1.0],
                "rho": float("inf"),
                "admissible": False,
                "witness": [],
            }
        err_abs = np.abs(v - y)
        ratios = np.divide(err_abs, t, out=np.where(err_abs > 0, np.inf, 0.0), where=t > 0)
        rho = float(np.max(ratios)) if np.isfinite(ratios).all() else float("inf")

        _, prop_err = propagated_error(e, X, spec)
        with np.errstate(all="ignore"):
            rel = prop_err / np.maximum(np.abs(v), 1e-300)
        adm = bool(np.isfinite(rel).all() and np.median(rel) < 1.0)
        used = [f for f in task.features if f in {str(s) for s in e.free_symbols}]
        out = {
            "fixed": True,
            "formula": expr_str,
            "transform": transform_name,
            "terms": list(structure_terms) if structure_terms is not None else [expr_str],
            "sources": [f"transform:{transform_name}"],
            "params": [[]],
            "coef": [0.0, 1.0],
            "rho": rho,
            "feasibility": "consistent_witness" if rho <= 1.0 else "fixed_expression_rejected",
            "admissible": adm,
            "admissible_median": float(np.median(rel)) if np.isfinite(rel).all() else float("inf"),
            "used_features": used,
        }
        if include_witness:
            out["witness"] = _witness_rows(task, X, y, rows, ratios)
        if check_interval:
            out["interval"] = interval_consistent_expr(expr_str, task.features, X, y, spec)
        return out
    except Exception as exc:
        return {
            "fixed": True,
            "formula": expr_str,
            "transform": transform_name,
            "terms": list(structure_terms) if structure_terms is not None else [expr_str],
            "sources": [f"transform:{transform_name}"],
            "params": [[]],
            "coef": [0.0, 1.0],
            "rho": float("inf"),
            "admissible": False,
            "error": repr(exc),
            "witness": [],
        }


def admissibility_median(task, s, rows, spec: ErrorSpec = None):
    """Largest per-term median relative propagated uncertainty."""
    spec = spec or ErrorSpec.from_task(task)
    X, _ = rows_view(task, rows)
    try:
        if s.get("fixed"):
            e, _ = parse_sympy(s["formula"], task.features, evaluate=False)
            V, E = propagated_error(e, X, spec)
            with np.errstate(all="ignore"):
                rel = E / np.maximum(np.abs(V), 1e-300)
            return float(np.median(rel)) if np.isfinite(rel).all() else float("inf")
        if not s.get("terms"):
            return 0.0
        V, (Ew, D, u_scale) = term_errors(terms_of(task, s), s["params"], X, spec)
        E = Ew + u_scale * sum(np.abs(Dk) for Dk in D.values()) if D else Ew
        with np.errstate(all="ignore"):
            rel = E / np.maximum(np.abs(V), 1e-300)
        return float(np.max(np.median(rel, axis=0))) if np.isfinite(rel).all() else float("inf")
    except Exception:
        return float("inf")


def admissible(task, s, rows, spec: ErrorSpec = None, *, limit=1.0):
    """Proposition 6 admissibility at the specified median relative uncertainty limit."""
    if "admissible_median" in s:
        return bool(s["admissible_median"] < limit)
    if s.get("fixed") and limit == 1.0:
        return bool(s.get("admissible", True))
    return admissibility_median(task, s, rows, spec=spec) < limit


def check_structure_on_rows(task, best_s, rows, *, final_formula=None, spec=None, check_interval=True):
    """Held-out existential structure consistency; intervals diagnose the emitted formula only."""
    spec = spec or ErrorSpec.from_task(task)
    expr = final_formula or formula(task, best_s)
    if not best_s.get("fixed") and "terms" in best_s and "params" in best_s:
        chk = check(task, terms_of(task, best_s), best_s["params"], rows, spec=spec)
        fitted = {**best_s, **chk}
        fitted.pop("admissible_median", None)
        adm = "coef" in chk and admissible(task, fitted, rows, spec=spec)
    else:
        chk = check_fixed_expr(
            task, expr, rows, transform_name=best_s.get("transform", "fixed"),
            structure_terms=best_s.get("terms"), spec=spec, include_witness=False, check_interval=False,
        )
        adm = chk["admissible"]
    out = {"cert_rho": float(chk["rho"]), "cert_admissible": bool(adm), "cert_interval": None}
    if check_interval:
        X, y = rows_view(task, rows)
        out["cert_interval"] = interval_consistent_expr(expr, task.features, X, y, spec)
    return out


def prune(task, S, rows, spec: ErrorSpec = None, max_checks: int = 64, deadline: float = None):
    """Add inclusion-minimal reductions of every consistent additive structure (greedy removal keeping rho <= 1)."""
    import time
    have = {_family_key(s.get("transform", "identity"), terms_of(task, s)): s for s in S if not s.get("fixed")}
    checks = 0
    for s in [s for s in S if s["rho"] <= 1.0 and not s.get("fixed")]:
        cur = s
        while len(cur["terms"]) > 1:
            best = None
            for i in range(len(cur["terms"])):
                if checks >= max_checks or (deadline is not None and time.monotonic() >= deadline):
                    return S
                sub = {k: cur[k][:i] + cur[k][i + 1 :] for k in ("terms", "sources", "params", "lower", "upper") if k in cur}
                sub_ts = terms_of(task, sub)
                key = _family_key(cur.get("transform", "identity"), sub_ts)
                if key not in have:
                    have[key] = {**sub, "transform": cur.get("transform", "identity"),
                                 **check(task, sub_ts, sub["params"], rows, spec=spec)}
                    checks += 1
                    S.append(have[key])
                r = have[key]
                if r["rho"] <= 1.0 and (best is None or r["rho"] < best["rho"]):
                    best = r
            if best is None:
                break
            cur = best
    return S


def close_supersets(S):
    """rho is monotone under adding finite additive terms (extra coefficients zero): propagate subset fit to supersets."""
    ok = [s for s in S if s["rho"] <= 1.0 and not s.get("fixed") and "coef" in s]
    for sup in S:
        if sup.get("fixed") or "coef" not in sup:
            continue
        keys = set(sup["terms"])
        sup_tr = sup.get("transform", "identity")
        for sub in ok:
            if sub is sup or sub.get("transform", "identity") != sup_tr:
                continue
            if not set(sub["terms"]) < keys or sub["rho"] >= sup["rho"]:
                continue
            idx = {t: i for i, t in enumerate(sub["terms"])}
            if any(not np.all((np.asarray(sub["params"][idx[t]]) >= np.asarray(lo)) &
                              (np.asarray(sub["params"][idx[t]]) <= np.asarray(hi)))
                   for t, lo, hi in zip(sup["terms"], sup.get("lower", [[]]*len(sup["terms"])),
                                        sup.get("upper", [[]]*len(sup["terms"])))
                   if t in idx and len(lo)):
                continue
            sup["coef"] = [sub["coef"][0]] + [sub["coef"][1 + idx[t]] if t in idx else 0.0 for t in sup["terms"]]
            sup["params"] = [sub["params"][idx[t]] if t in idx else p for t, p in zip(sup["terms"], sup["params"])]
            sup["rho"] = sub["rho"]
            sup["closed_from"] = sub["terms"]
    return S


def predictor(task, s):
    if s.get("fixed"):
        e, loc = parse_sympy(s["formula"], task.features, evaluate=False)
        used = [f for f in task.features if f in {str(sym) for sym in e.free_symbols}]
        fn = sp.lambdify([loc[f] for f in used], e, modules=NP_MODULES)
        return lambda X: fn(*[X[k] for k in used]) if used else np.full(len(next(iter(X.values()))), float(e))
    if "coef" not in s:
        return lambda X: np.full(len(next(iter(X.values()))), np.nan)
    ts = terms_of(task, s)
    c, ps = s["coef"], s["params"]
    return lambda X: c[0] + sum(cj * t.value(X, tuple(p)) for cj, t, p in zip(c[1:], ts, ps))


def same_function(a, b, *, same_tol=SAME, overlap=OVERLAP, noise_rel=0.0, noise_abs=0.0):
    """Agreement on finite common probes, with at least overlap finite coverage.

    Without declared noise: NMSE < same_tol. With a declared per-point noise bound
    b(v) = noise_rel |v| + noise_abs: |a - b| <= b(a) + b(b) at every common probe.
    """
    noisy = noise_rel > 0.0 or noise_abs > 0.0
    for k in a:
        fa, fb = np.isfinite(a[k]), np.isfinite(b[k])
        mask = fa & fb
        either = fa | fb
        if not either.any() or mask.sum() < overlap * either.sum():
            return False
        d, ref = a[k][mask], b[k][mask]
        if noisy:
            band = noise_rel * (np.abs(d) + np.abs(ref)) + 2.0 * noise_abs
            if not bool(np.all(np.abs(d - ref) <= band)):
                return False
            continue
        v = float(np.var(ref))
        nm = float(np.mean((d - ref) ** 2) / v) if v > 0 else float(np.mean((d - ref) ** 2))
        if not nm < same_tol:
            return False
    return True


def _components(same_mat):
    visited, groups = set(), []
    for i in range(len(same_mat)):
        if i in visited:
            continue
        comp, stack = [], [i]
        visited.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, same in enumerate(same_mat[u]):
                if same and v not in visited:
                    visited.add(v)
                    stack.append(v)
        groups.append(comp)
    return groups


def decide_levels(task, S, probe_X=None, *, same_tol=SAME, overlap=OVERLAP, admissible_limit=1.0):
    """Probe agreement and declared-basis agreement among fitted consistent witnesses."""
    scope = {"certification_scope": "fitted_witness_pool", "structure_relation": "transform_and_declared_basis",
             "unresolved_candidates": sum(s.get("rho", float("inf")) > 1.0 and
                                          s.get("feasibility") != "proved_infeasible" and
                                          not s.get("fixed", False) for s in S)}
    ok = []
    for s in S:
        if not (s["rho"] <= 1.0 and (s.get("fixed") or "coef" in s)):
            continue
        adm = s.get("admissible", True)
        if admissible_limit != 1.0:
            if "admissible_median" in s:
                adm = s["admissible_median"] < admissible_limit
            elif s.get("fixed") or ("terms" in s and "params" in s):
                rows = np.sort(np.concatenate([task.fit, task.val]))
                adm = admissible(task, s, rows, limit=admissible_limit)
        if adm:
            ok.append(s)
    keys = [(s.get("transform", "identity"), basis(s)) for s in ok]
    minimal = [
        s
        for s, (tr, k) in zip(ok, keys)
        if not any(tr2 == tr and b < k for tr2, b in keys)
    ]
    if not minimal:
        return {
            **scope,
            "function_verdict": "abstain: none consistent", "structure_verdict": "abstain: none consistent",
            "verdict": "abstain: none consistent", "chosen": [], "minimal": [],
            "n_function_classes": 0, "n_structure_classes": 0, "representative": None,
        }
    domain_X = task.X if probe_X is None else probe_X
    panels = probes(domain_X)
    preds = []
    for s in minimal:
        f = predictor(task, s)
        with np.errstate(all="ignore"):
            preds.append({
                k: np.broadcast_to(np.asarray(f(Xp), float), (len(next(iter(Xp.values()))),))
                for k, Xp in panels.items()
            })

    n_min = len(minimal)
    noise = {"noise_rel": float(task.meta.get("noise_bound", 0.0)), "noise_abs": float(task.meta.get("noise_abs", 0.0))}
    same_mat = np.eye(n_min, dtype=bool).tolist()
    for i, j in itertools.combinations(range(n_min), 2):
        same_mat[i][j] = same_mat[j][i] = (
            same_function(preds[i], preds[j], same_tol=same_tol, overlap=overlap, **noise)
            and same_function(preds[j], preds[i], same_tol=same_tol, overlap=overlap, **noise)
        )
    fn_groups = _components(same_mat)
    fn_ok = all(all(row) for row in same_mat)
    n_fn = len(fn_groups) if fn_ok else max(len(fn_groups), 2)
    fn_verdict = "certify_function" if fn_ok else f"abstain: {n_fn} distinct consistent functions"
    structure_verdict = fn_verdict
    n_struct = n_fn
    if fn_ok:
        n_struct = len({(s.get("transform", "identity"), basis(s)) for s in minimal})
        struct_ok = n_struct == 1
        structure_verdict = ("certify_structure" if struct_ok else
                             f"abstain: structurally ambiguous ({n_struct} distinct structures)")
    def representative(indices):
        return certified([minimal[i] for i in indices], task=task, probe_X=panels["box"],
                         predictions=[preds[i]["box"] for i in indices])

    chosen = minimal if fn_ok else [representative(g) for g in fn_groups]
    return {
        **scope,
        "function_verdict": fn_verdict, "structure_verdict": structure_verdict,
        "verdict": "certify" if fn_ok else fn_verdict, "chosen": chosen, "minimal": minimal,
        "n_function_classes": n_fn, "n_structure_classes": n_struct,
        "representative": representative(range(n_min)) if fn_ok else None,
    }


def decide(task, S, probe_X=None, *, level="function", same_tol=SAME, overlap=OVERLAP):
    """Backward-compatible decision tuple, with optional structure-level certification."""
    if level not in ("function", "structure"):
        raise ValueError("level must be 'function' or 'structure'")
    result = decide_levels(task, S, probe_X, same_tol=same_tol, overlap=overlap)
    verdict = result["verdict"] if level == "function" else result["structure_verdict"]
    return verdict, result["chosen"]


def support_degenerate(task, limit=0.05, max_rows=20000):
    """True when some input is (to NN accuracy) a function of the others on discovery rows."""
    from scipy.spatial import cKDTree

    X = np.column_stack([task.X[k] for k in task.features])
    if len(X) > max_rows:
        X = X[np.random.default_rng(0).permutation(len(X))[:max_rows]]
    if X.shape[1] < 2:
        return False
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    for k in range(Z.shape[1]):
        others = np.delete(Z, k, axis=1)
        _, idx = cKDTree(others).query(others, k=2)
        if np.sqrt(np.mean((Z[idx[:, 1], k] - Z[:, k]) ** 2)) / np.sqrt(2) < limit:
            return True
    return False


def formula(task, s):
    if s.get("fixed"):
        return s["formula"]
    if "coef" not in s:
        return None
    ts = terms_of(task, s)
    c = s["coef"]
    return " + ".join(
        [repr(float(c[0]))] + [f"{float(cj)!r}*({t.render(tuple(p))})" for cj, t, p in zip(c[1:], ts, s["params"])]
    )


def certified(chosen, *, task=None, probe_X=None, predictions=None, features=None):
    """Select the cleanest representative from the certified equivalence class.

    Penalizes huge cancellation before term count, parameter count, expression length, and rho.
    `features` names the input variables when neither `task` nor `probe_X` is given, so that fixed
    formulas parse variables such as `gamma` as symbols.
    """
    X = (task.X if task is not None else None) if probe_X is None else probe_X

    def huge_cancel(s, pred):
        if s.get("fixed"):
            features_ = list(X) if X is not None else (task.features if task is not None else list(features or []))
            e, loc = parse_sympy(s["formula"], features_, evaluate=False)
            if not e.is_Add:
                return False
            terms = sp.Add.make_args(e)
            c = np.asarray([float(sp.Mul(*sp.Mul.make_args(t)).as_coeff_Mul()[0]) for t in terms])
            if X is not None:
                fn = sp.lambdify([loc[f] for f in features_], terms, modules=NP_MODULES)
                values = fn(*[X[f] for f in features_])
        else:
            c = np.asarray(s.get("coef", []), float)
            if X is not None:
                values = [c[0]] + [cj * t.value(X, tuple(p))
                                   for cj, t, p in zip(c[1:], terms_of(task, s), s["params"])]
        if X is not None:
            with np.errstate(all="ignore"):
                contributions = np.vstack([np.broadcast_to(v, (len(next(iter(X.values()))),)) for v in values])
                net = contributions.sum(0) if pred is None else pred
                peak = np.max(np.abs(contributions), axis=0)
                opposing = (contributions.min(0) < 0) & (contributions.max(0) > 0)
                return bool(np.any(opposing & (peak > 1e2 * np.maximum(np.abs(net), 1e-12))))
        return bool(np.any(c < 0) and np.any(c > 0) and np.max(np.abs(c)) > 1e2
                    and np.max(np.abs(c)) > 1e2 * max(abs(c.sum()), 1e-12))

    preds = [None] * len(chosen) if predictions is None else predictions
    flags = [huge_cancel(s, pred) for s, pred in zip(chosen, preds)]
    clean_exists = not all(flags)
    return min(
        zip(chosen, flags),
        key=lambda pair: (
            pair[1] and clean_exists,
            *_representative_key(pair[0]),
        ),
    )[0]


def _representative_key(s):
    """Parsimony ordering within the same cancellation class."""
    return (
        len(s["terms"]),
        sum(len(p) for p in s.get("params", [])),
        sum(1 for t in s["terms"] if "k1" in t or "k2" in t),
        len(s.get("formula", "")) if s.get("fixed") else 0,
        s["rho"],
    )


def certify_pool(task, additive_assemblies, fixed_entries, rows, spec: ErrorSpec = None, cache: dict = None,
                 probe_X=None, deadline: float = None):
    """Run the exact judge over an explicit pool of additive assemblies and fixed transformed expressions.

    Used inside `loop.py` so search-time verification and final certification share ONE exact judge.
    Cache keys include `(id(task.y), spec, rows.tobytes(), full-precision params)` so cache hits never alias.
    """
    import time
    spec = spec or ErrorSpec.from_task(task)
    cache = {} if cache is None else cache
    rows_bytes = np.asarray(rows, dtype=np.int64).tobytes()
    S, seen = [], set()

    for a in additive_assemblies:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if a is None or not a.terms:
            continue
        p_sig = tuple(sorted((t.expr, tuple(float(x) for x in p), tuple(t.lower), tuple(t.upper))
                             for t, p in zip(a.terms, a.params)))
        if ("identity", p_sig) in seen:
            continue
        seen.add(("identity", p_sig))
        c_key = ("add", getattr(task, "name", ""), id(task.y), spec, rows_bytes, p_sig)
        if c_key not in cache:
            if len(cache) >= 2048:
                cache.pop(next(iter(cache)))
            cache[c_key] = {
                "transform": "identity",
                "terms": [t.expr for t in a.terms],
                "sources": [t.source for t in a.terms],
                "val_nmse": float(a.val_nmse),
                **check(task, a.terms, a.params, rows, spec=spec, include_witness=True),
            }
        S.append(dict(cache[c_key]))

    for fe in fixed_entries:
        if deadline is not None and time.monotonic() >= deadline:
            break
        tr_name = fe["transform"]
        f_expr = fe["formula"]
        s_terms = list(fe["terms"] if "terms" in fe else [f_expr])
        key = (tr_name, frozenset(s_terms), f_expr)
        if key in seen:
            continue
        seen.add(key)
        c_key = ("fixed", getattr(task, "name", ""), id(task.y), spec, rows_bytes, tr_name, f_expr, tuple(sorted(s_terms)))
        if c_key not in cache:
            if len(cache) >= 2048:
                cache.pop(next(iter(cache)))
            rec = check_fixed_expr(
                task,
                f_expr,
                rows,
                transform_name=tr_name,
                structure_terms=s_terms,
                spec=spec,
                include_witness=True,
            )
            rec["val_nmse"] = float(fe.get("val_nmse", float("inf")))
            cache[c_key] = rec
        S.append(dict(cache[c_key]))

    S = close_supersets(prune(task, S, rows, spec=spec, deadline=deadline))
    for s in S:
        if s["rho"] <= 1.0 and "admissible" not in s:
            s["admissible"] = admissible(task, s, rows, spec=spec)
    verdict, chosen = decide(task, S, probe_X=probe_X)
    return verdict, chosen, S
