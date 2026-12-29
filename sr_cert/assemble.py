"""Sparse additive assembly, beam search and variable-projection refinement."""
from dataclasses import dataclass, field
import time
import numpy as np
from scipy.optimize import least_squares
from .polish import collapse_degeneracies
from .vocab import ast_complexity

KMAX = 6
BEAM = 30
REFINE_TOP = 5
FACTOR = 10.0
FIT_SUBSAMPLE = 1200
NUMERICAL_REVISION = "20261205_weight_scaling"


def nmse(pred, y):
    v = float(np.var(y))
    return float(np.mean((pred - y) ** 2) / v) if v > 0 else float(np.mean((pred - y) ** 2))


def _scaled_lstsq(A: np.ndarray, y: np.ndarray, w=None) -> np.ndarray:
    """Column-scaled least squares with bounded intermediate weighted products."""
    with np.errstate(over="ignore"):
        Aw = A if w is None else A * w[:, None]
        yw = y if w is None else y * w
    if w is not None and (not np.isfinite(Aw).all() or not np.isfinite(yw).all()):
        columns = np.abs(A).max(axis=0)
        columns[columns == 0.0] = 1.0
        weights = w / np.max(np.abs(w))

        return _scaled_lstsq((A / columns) * weights[:, None], y * weights) / columns
    s = np.abs(Aw).max(axis=0)
    s[~(s > 0.0) | ~np.isfinite(s)] = 1.0
    return np.linalg.lstsq(Aw / s, yw, rcond=None)[0] / s


@dataclass
class Assembly:
    terms: list
    params: list
    coef: np.ndarray
    fit_nmse: float
    val_nmse: float
    cert_nmse: float = None
    drops: list = field(default_factory=list)
    formula: str = ""
    transform_name: str = "identity"
    complexity: int = 1

    def design(self, X):
        return np.column_stack([t.value(X, p) for t, p in zip(self.terms, self.params)])

    def predict(self, X):
        A = self.design(X)
        return self.coef[0] + A @ self.coef[1:]

    def describe(self):
        return [
            {"term": t.expr, "params": dict(zip(t.params, map(float, p))), "coef": float(c), "source": t.source}
            for t, p, c in zip(self.terms, self.params, self.coef[1:])
        ]

    @property
    def n_params(self) -> int:
        return sum(len(p) for p in self.params)


def fit_subsample_rows(task, n_max: int = FIT_SUBSAMPLE) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.sort(rng.permutation(task.fit)[:n_max])


class Library:
    """Subsampled design library reusable across all transforms within a round.

    Accepts a dictionary of subsampled columns or a task to subsample with `fit_subsample_rows`.
    """

    def __init__(self, terms, task_or_X, rows=None):
        self.terms = terms
        if isinstance(task_or_X, dict):
            X_sub = task_or_X
            self.rows = rows
        else:
            task = task_or_X
            self.rows = fit_subsample_rows(task) if rows is None else rows
            X_sub = {k: v[self.rows] for k, v in task.X.items()}
        cols, owner, point, has_param = [], [], [], []
        n = len(next(iter(X_sub.values())))
        for i, t in enumerate(terms):
            for p in t.grid:
                v = t.value(X_sub, p)
                if np.isfinite(v).all() and float(np.std(v)) > 0.0:
                    cols.append(v)
                    owner.append(i)
                    point.append(p)
                    has_param.append(bool(t.params))
        if not cols:
            self.A = np.zeros((n, 0))
            self.owner = np.zeros(0, dtype=int)
            self.point = []
            self.ext = np.zeros(0, dtype=bool)
            self.has_param = np.zeros(0, dtype=bool)
            return
        self.A = np.column_stack(cols)
        self.owner = np.asarray(owner, dtype=int)
        self.point = point
        self.ext = np.array([terms[i].source != "base" for i in owner], dtype=bool)
        self.has_param = np.asarray(has_param, dtype=bool)


def _beam(Z, y, owner, ext, kmax, max_ext=3, has_param=None, deadline=None):
    """Stratified beam search.

    When `has_param` is provided, protects both parameter-free base subsets and non-base LLM strata
    (returning `(rss, subset, (n_ext, any_param))`). When `has_param` is None (legacy signature),
    stratifies by `n_ext` only and returns `(rss, subset, n_ext)`.

    Each frontier entry carries an orthonormal basis Q of its columns, the residual r and the squared
    projections ||Q^T z_j||^2 of every library column, extended by one Gram-Schmidt step per added
    column. Since r is orthogonal to span(Q), r @ (I - QQ^T) z_j = r @ z_j and
    ||(I - QQ^T) z_j||^2 = ||z_j||^2 - ||Q^T z_j||^2, so a step costs one pass over Z per entry.
    """
    n = Z.shape[0]
    zz = np.einsum("ij,ij->j", Z, Z)
    frontier = [((), np.zeros((n, 0)), y.copy(), float(y @ y), np.zeros(Z.shape[1]))]
    out = {}
    stratify_param = has_param is not None
    for K in range(1, kmax + 1):
        if deadline is not None and time.monotonic() >= deadline:
            break
        cand = {}
        for fi, (subset, Q, r, rss, proj2) in enumerate(frontier):
            if deadline is not None and time.monotonic() >= deadline:
                break
            nc = zz - proj2
            gain = (r @ Z) ** 2 / np.where(nc > 1e-12, nc, np.inf)
            order = np.argsort(-gain)
            _, first = np.unique(owner[order], return_index=True)
            picks = order[np.sort(first)]
            used = {owner[j] for j in subset}
            n_ext = int(ext[list(subset)].sum()) if subset else 0
            if stratify_param:
                taken = {(False, False): 0, (False, True): 0, (True, False): 0, (True, True): 0}
                for j in picks:
                    cat = (bool(ext[j]), bool(has_param[j]))
                    if owner[j] in used or taken[cat] >= BEAM or (cat[0] and n_ext >= max_ext):
                        continue
                    taken[cat] += 1
                    cand.setdefault(tuple(sorted(subset + (int(j),))), (rss - gain[j], fi, int(j)))
                    if all(v >= BEAM for v in taken.values()):
                        break
            else:
                taken = {False: 0, True: 0}
                for j in picks:
                    e = bool(ext[j])
                    if owner[j] in used or taken[e] >= BEAM or (e and n_ext >= max_ext):
                        continue
                    taken[e] += 1
                    cand.setdefault(tuple(sorted(subset + (int(j),))), (rss - gain[j], fi, int(j)))
                    if taken[False] >= BEAM and taken[True] >= BEAM:
                        break
        strata = {}
        for key, v in sorted(cand.items(), key=lambda kv: kv[1][0]):
            n_e = int(ext[list(key)].sum())
            s_id = (n_e, int(has_param[list(key)].any())) if stratify_param else n_e
            if len(strata.setdefault(s_id, [])) < BEAM:
                strata[s_id].append((key, v[1], v[2]))
        new = []
        for items in strata.values():
            for key, fi, j in items:
                _, Qp, rp, _, p2 = frontier[fi]
                z = Z[:, j]
                q = z - Qp @ (Qp.T @ z)
                q = q - Qp @ (Qp.T @ q)
                nq = float(np.linalg.norm(q))
                if nq > 1e-10 * max(float(np.linalg.norm(z)), 1.0):
                    q = q / nq
                    pz = q @ Z
                    new.append((key, np.column_stack([Qp, q]), rp - q * float(q @ rp), 0.0, p2 + pz * pz))
                else:
                    new.append((key, Qp, rp.copy(), 0.0, p2))
        frontier = [(key, Qk, r, float(r @ r), p2) for key, Qk, r, _, p2 in new]
        if stratify_param:
            out[K] = sorted(
                ((f[3], f[0], (int(ext[list(f[0])].sum()), int(has_param[list(f[0])].any()))) for f in frontier),
                key=lambda x: x[0],
            )
        else:
            out[K] = sorted(((f[3], f[0], int(ext[list(f[0])].sum())) for f in frontier), key=lambda x: x[0])
    for K, (rss, key) in _backward_path(Z, y, owner, ext, kmax, max_ext, deadline).items():
        if K not in out or any(s == key for _, s, _ in out[K]):
            continue
        s_id = (int(ext[list(key)].sum()), 0) if stratify_param else int(ext[list(key)].sum())
        out[K] = sorted(out[K] + [(rss, key, s_id)], key=lambda x: x[0])
    return out


def _backward_path(Z, y, owner, ext, kmax, max_ext, deadline=None):
    """Backward elimination over the parameter-free columns (owners with a single library column).

    Starts from all such columns and repeatedly drops the column whose removal raises the residual
    least, recording the subset reached at each size <= kmax. Forward selection loses subsets whose
    members explain little on their own but much jointly; elimination from the full set keeps them.
    """
    counts = np.bincount(owner)
    cols = [j for j in range(Z.shape[1]) if counts[owner[j]] == 1]
    if not cols:
        return {}


    Q, R = np.linalg.qr(Z[:, cols])
    qy = Q.T @ y
    r0 = y - Q @ qy
    offset = float(r0 @ r0)
    pos = {j: i for i, j in enumerate(cols)}

    def rss_of(S):
        A = R[:, [pos[j] for j in S]]
        coef, *_ = np.linalg.lstsq(A, qy, rcond=None)
        r = qy - A @ coef
        return offset + float(r @ r)

    S, path = list(cols), {}
    while S:
        if deadline is not None and time.monotonic() >= deadline:
            break
        n_ext = int(ext[S].sum())
        if len(S) <= kmax and n_ext <= max_ext:
            path[len(S)] = (rss_of(S), tuple(sorted(int(j) for j in S)))
        if len(S) == 1:
            break
        drops = [(rss_of(S[:i] + S[i + 1:]), i) for i in range(len(S))]
        S.pop(min(drops)[1])
    return path


def refine(task, terms, params0, target_y=None, sample_weights=None, deadline=None):
    """Variable projection with unit-max column scaling and optional per-row 1/tau weights."""
    X = task.X
    y = task.y if target_y is None else target_y
    fit, val = task.fit, task.val
    sizes = [len(t.params) for t in terms]
    p0 = np.array([v for p in params0 for v in p], float)
    sub = fit[:: max(1, len(fit) // 800)]
    Xs = {k: v[sub] for k, v in X.items()}
    ws = None if sample_weights is None else sample_weights[sub]
    wf = None if sample_weights is None else sample_weights[fit]

    def unpack(p):
        out, i = [], 0
        for s in sizes:
            out.append(tuple(p[i : i + s]))
            i += s
        return out

    def design(Xd, p):
        cols = [t.value(Xd, q) for t, q in zip(terms, unpack(p))]
        return np.column_stack([np.ones_like(cols[0])] + cols)

    def resid_fn(p):
        A = design(Xs, p)
        if not np.isfinite(A).all():
            return np.full(len(sub), 1e6)
        w = _scaled_lstsq(A, y[sub], ws)
        r = A @ w - y[sub]
        return r if ws is None else r * ws

    if deadline is not None and time.monotonic() >= deadline:
        return None
    p = p0
    if len(p0):
        lb = np.array([v for t in terms for v in t.lower], float)
        ub = np.array([v for t in terms for v in t.upper], float)
        x0 = np.clip(p0, np.where(np.isfinite(lb), lb + 1e-12, lb), np.where(np.isfinite(ub), ub - 1e-12, ub))
        try:
            p = least_squares(resid_fn, x0, bounds=(lb, ub), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=150).x
        except Exception:
            p = p0
        if deadline is not None and time.monotonic() >= deadline:
            return None

    Xf = {k: v[fit] for k, v in X.items()}
    A = design(Xf, p)
    if not np.isfinite(A).all():
        return None
    w = _scaled_lstsq(A, y[fit], wf)
    Xv = {k: v[val] for k, v in X.items()}
    Av = design(Xv, p)
    if not np.isfinite(Av).all():
        return None
    a = Assembly(
        terms=list(terms),
        params=unpack(p),
        coef=w,
        fit_nmse=nmse(A @ w, y[fit]),
        val_nmse=nmse(Av @ w, y[val]),
    )
    a.complexity = sum(t.complexity for t in terms) + len(terms) + len(p)
    return a


def _polish_local(task, lib: Library, cur: Assembly, Zs: np.ndarray, rows: np.ndarray,
                  target_y=None, sample_weights=None, passes=3, top=6, deadline=None):
    y = task.y if target_y is None else target_y

    def key(a):
        return tuple(sorted(t.expr for t in a.terms))

    for _ in range(passes):
        if deadline is not None and time.monotonic() >= deadline:
            break
        changed = False
        for i in range(len(cur.terms)):
            if deadline is not None and time.monotonic() >= deadline:
                break
            if len(cur.terms) == 1:
                break
            r = refine(
                task,
                cur.terms[:i] + cur.terms[i + 1 :],
                cur.params[:i] + cur.params[i + 1 :],
                target_y=target_y,
                sample_weights=sample_weights,
                deadline=deadline,
            )
            if r and r.val_nmse <= max(3.0 * cur.val_nmse, 1e-15):
                cur, changed = r, True
                break
        if changed:
            continue
        Xr = {k: v[rows] for k, v in task.X.items()}
        A = np.column_stack([np.ones(len(rows))] + [t.value(Xr, p) for t, p in zip(cur.terms, cur.params)])
        res = y[rows] - A @ _scaled_lstsq(A, y[rows])
        Q, _ = np.linalg.qr(A)
        C = Zs - Q @ (Q.T @ Zs)
        nc = np.einsum("ij,ij->j", C, C)
        gain = (res @ C) ** 2 / np.where(nc > 1e-12, nc, np.inf)
        have = {t.expr for t in cur.terms}
        cands, seen = [], set()
        for j in np.argsort(-gain):
            t = lib.terms[lib.owner[j]]
            if t.expr in have or t.expr in seen:
                continue
            seen.add(t.expr)
            cands.append(j)
            if len(cands) >= top:
                break
        best = None
        for i in range(len(cur.terms)):
            if deadline is not None and time.monotonic() >= deadline:
                break
            for j in cands:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                t = lib.terms[lib.owner[j]]
                r = refine(
                    task,
                    cur.terms[:i] + [t] + cur.terms[i + 1 :],
                    cur.params[:i] + [lib.point[j]] + cur.params[i + 1 :],
                    target_y=target_y,
                    sample_weights=sample_weights,
                    deadline=deadline,
                )
                if r and r.val_nmse < cur.val_nmse / 10.0 and (best is None or r.val_nmse < best.val_nmse):
                    best = r
        if best is None or key(best) == key(cur):
            break
        cur = best
    return cur


def render(a: Assembly) -> str:
    parts = [repr(float(a.coef[0]))]
    for t, p, c in zip(a.terms, a.params, a.coef[1:]):
        parts.append(f"{float(c)!r}*({t.render(p)})")
    return " + ".join(parts)


def assemble_top(
    task,
    terms,
    *,
    lib: Library = None,
    rows: np.ndarray = None,
    target_y=None,
    sample_weights=None,
    transform_name: str = "identity",
    kmax: int = KMAX,
    top_m: int = 6,
    deadline: float = None,
) -> list:
    """Assemble Top-M distinct refined & M2-collapsed candidates (reusing `lib` across transforms)."""
    if not terms:
        return []
    y = task.y if target_y is None else target_y
    if lib is None:
        rows = fit_subsample_rows(task) if rows is None else rows
        X_sub = {k: v[rows] for k, v in task.X.items()}
        lib = Library(terms, X_sub, rows=rows)
    else:
        rows = lib.rows if rows is None else rows
    if lib.A.shape[1] == 0:
        return []

    Ar = lib.A
    mu, sd = Ar.mean(axis=0), Ar.std(axis=0)
    sd[sd == 0.0] = 1.0
    Zs = (Ar - mu) / sd

    if sample_weights is not None:
        wr = sample_weights[rows]
        med = float(np.median(wr[wr > 0])) if np.any(wr > 0) else 1.0
        wr = np.clip(wr / med, 1e-4, 1e4)
        yr = y[rows]
        w2 = wr * wr
        y_mean = float(np.sum(w2 * yr) / np.sum(w2))
        yc = (yr - y_mean) * wr
        Zc = (Zs - np.average(Zs, axis=0, weights=w2)) * wr[:, None]
    else:
        yc = y[rows] - y[rows].mean()
        Zc = Zs - Zs.mean(axis=0)

    max_ext = 3 if (~lib.ext).any() else kmax
    paths = _beam(
        Zc / np.sqrt(len(rows)),
        yc / np.sqrt(len(rows)),
        lib.owner,
        lib.ext,
        kmax,
        max_ext=max_ext,
        has_param=lib.has_param,
        deadline=deadline,
    )

    def _ref(t_obj, ts, ps, sample_weights=None):
        if deadline is not None and time.monotonic() >= deadline:
            return None
        return refine(t_obj, ts, ps, target_y=target_y, sample_weights=sample_weights, deadline=deadline)

    pool = {}
    for K in range(1, kmax + 1):
        if deadline is not None and time.monotonic() >= deadline:
            break
        per = {}
        for _, subset, s_id in paths.get(K, ()):
            if len(per.setdefault(s_id, [])) < REFINE_TOP:
                per[s_id].append(subset)
        for subset in (x for v in per.values() for x in v):
            if deadline is not None and time.monotonic() >= deadline:
                break
            ts = [lib.terms[lib.owner[j]] for j in subset]
            ps = [lib.point[j] for j in subset]
            r = refine(task, ts, ps, target_y=target_y, sample_weights=sample_weights, deadline=deadline)
            if r is None:
                continue
            r.transform_name = transform_name
            key = tuple(sorted(t.expr for t in r.terms))
            prev = pool.get(key)
            if prev is None or r.val_nmse < prev.val_nmse:
                pool[key] = r

    pool = {k: a for k, a in pool.items() if np.isfinite(a.val_nmse)}
    if not pool:
        return []

    ranked = sorted(pool.values(), key=lambda a: (a.val_nmse, a.complexity, a.n_params))
    floor = ranked[0].val_nmse
    parsimonious = min(
        [a for a in ranked if a.val_nmse <= FACTOR * floor],
        key=lambda a: (a.complexity, a.n_params, a.val_nmse),
    )
    polished = []
    def _strictly_simpler(a_col, a):
        if a_col is None:
            return False
        old_key = tuple(sorted(t.expr for t in a.terms))
        new_key = tuple(sorted(t.expr for t in a_col.terms))
        if old_key == new_key:
            return False
        old_score = (len(a.terms), a.n_params, sum(t.complexity for t in a.terms))
        new_score = (len(a_col.terms), a_col.n_params, sum(t.complexity for t in a_col.terms))
        return new_score < old_score

    for seed in (ranked[0], parsimonious):
        if deadline is not None and time.monotonic() >= deadline:
            break
        p = _polish_local(task, lib, seed, Zs, rows, target_y=target_y, sample_weights=sample_weights,
                          deadline=deadline)
        p.transform_name = transform_name
        c = collapse_degeneracies(task, p, terms, _ref, sample_weights=sample_weights)
        c.transform_name = transform_name
        item = c if _strictly_simpler(c, p) else p
        if item is c:
            pool.pop(tuple(sorted(t.expr for t in p.terms)), None)
        polished.append(item)
        key = tuple(sorted(t.expr for t in item.terms))
        prev = pool.get(key)
        if prev is None or item.val_nmse < prev.val_nmse:
            pool[key] = item

    all_cands = sorted(pool.values(), key=lambda a: (a.val_nmse, a.complexity, a.n_params))
    best_floor = all_cands[0].val_nmse
    in_band = sorted(
        [a for a in all_cands if a.val_nmse <= max(1e3 * best_floor, 1e-8)],
        key=lambda a: (a.complexity, a.n_params, a.val_nmse),
    )
    chosen, seen = [], set()
    for a in polished + in_band[:3] + all_cands:
        if deadline is not None and time.monotonic() >= deadline:
            break
        key = tuple(sorted(t.expr for t in a.terms))
        if key in seen:
            continue
        a_col = collapse_degeneracies(task, a, terms, _ref, sample_weights=sample_weights)
        cand = a_col if _strictly_simpler(a_col, a) else a
        ckey = tuple(sorted(t.expr for t in cand.terms))
        if ckey in seen:
            continue
        seen.add(ckey)
        cand.transform_name = transform_name
        cand.formula = render(cand)
        cand.complexity = ast_complexity(cand.formula, task.features)
        chosen.append(cand)
        if len(chosen) >= top_m:
            return chosen
    return chosen
