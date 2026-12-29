"""Search for competing structures in the active target spaces."""
import numpy as np
from .assemble import Library, _beam, fit_subsample_rows, refine


TOP_PER_SIZE = 8


def candidates(task, terms, top=TOP_PER_SIZE, kmax=6, lib=None, rows=None, target_y=None, sample_weights=None,
               deadline: float = None):
    """Beam-search structures refined by variable projection; up to `top` distinct structures per size.

    Supports optional transformed target `target_y` and `sample_weights` (1/tau_z) so transform-space
    competitor scanning uses the exact same beam expansion as original space.
    """
    import time
    if not terms or (deadline is not None and time.monotonic() >= deadline):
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
    sd = Ar.std(0)
    sd[sd == 0] = 1.0
    Zs = (Ar - Ar.mean(0)) / sd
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
        Zc = Zs - Zs.mean(0)
    max_ext = 3 if (~lib.ext).any() else kmax
    paths = _beam(Zc / np.sqrt(len(rows)), yc / np.sqrt(len(rows)), lib.owner, lib.ext, kmax, max_ext, deadline=deadline)
    out, seen = [], set()
    for K in range(1, kmax + 1):
        if deadline is not None and time.monotonic() >= deadline:
            break
        n = 0
        for _, subset, _ in paths.get(K, ()):
            if deadline is not None and time.monotonic() >= deadline:
                break
            ts = [lib.terms[lib.owner[j]] for j in subset]
            key = tuple(sorted(t.expr for t in ts))
            if key in seen:
                continue
            seen.add(key)
            a = refine(task, ts, [lib.point[j] for j in subset], target_y=target_y,
                       sample_weights=sample_weights, deadline=deadline)
            if a is not None:
                out.append(a)
                n += 1
            if n >= top:
                break
    return out
