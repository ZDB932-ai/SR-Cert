"""Propose, assemble and verify on search rows, then test the locked equation on holdout rows."""
import dataclasses
import signal
import threading
import time
from pathlib import Path
import numpy as np
from .assemble import _scaled_lstsq, Library, assemble_top, fit_subsample_rows, nmse, refine, render
from .consistency import candidates as competitors
from .certify import (
    RULE_VERSION,
    basis,
    certified,
    certify_pool,
    check_fixed_expr,
    check_structure_on_rows,
    clear_caches,
    decide_levels,
    formula as struct_formula,
    predictor,
    support_degenerate,
    term_errors,
    terms_of,
    finite,
    rows_view,
)
from .errorbound import ErrorSpec
from .falsify import prove_infeasible_orthants
from .llm import LLMResponseError
from .polish import collapse_degeneracies, symbolic_polish
from .propose import LLMProposer, Proposer
from .transform import identity_transform, prior_transforms
from .vocab import ast_complexity, make_term, parse_sympy, table

POLISH_REVISION = "20261205_search_deadline"


class _PolishDeadline(BaseException):
    pass


def _polish_expired(signum, frame):
    raise _PolishDeadline()


SEARCH_MAX_ROWS = 4000
MAX_VOCAB = 80
DECISION_FIELDS = ("verdict", "function_verdict", "structure_verdict", "n_function_classes", "n_structure_classes")


def _search_rows(task, max_rows: int = SEARCH_MAX_ROWS) -> np.ndarray:
    """Explicit search-time consistency rows drawn strictly from fit + val (never task.cert)."""
    pool = np.concatenate([task.fit, task.val])
    if len(pool) <= max_rows:
        return np.sort(pool)
    rng = np.random.default_rng(1)
    return np.sort(rng.choice(pool, size=max_rows, replace=False))


def _closure_features(task, Xf, best_s):
    """All low-dimensional inputs, otherwise the four most residual-correlated fit inputs."""
    if len(task.features) <= 5:
        return task.features
    target = task.y[task.fit]
    if best_s is not None:
        try:
            pred = np.broadcast_to(np.asarray(predictor(task, best_s)(Xf), float), target.shape)
            if np.isfinite(pred).all():
                target = target - pred
        except Exception:
            pass
    scores = []
    for i, f in enumerate(task.features):
        x = np.asarray(Xf[f], float)
        mask = np.isfinite(x) & np.isfinite(target)
        xc, yc = x[mask], target[mask]
        xc, yc = xc - xc.mean(), yc - yc.mean()
        denom = np.linalg.norm(xc) * np.linalg.norm(yc)
        corr = abs(float(xc @ yc) / denom) if denom > 0 else 0.0
        scores.append((-corr, i, f))
    return [f for _, _, f in sorted(scores)[:4]]


def _add_proposed_terms(task, vocab, proposed, Xf, best_s, round_no):
    """Add at most six proposed and ten residual-closure terms per round."""
    features = _closure_features(task, Xf, best_s)
    have, added = {t.expr for t in vocab}, []

    llm_terms = list(proposed)[:6]
    def candidates():
        yield from llm_terms
        for t in llm_terms:
            for f in features:
                try:
                    yield make_term(f"{f}*({t.expr})", task.features, t.params, t.lower, t.upper,
                                    source=f"llm_r{round_no}_x{f}")
                except ValueError:
                    continue

    n_llm = 0
    n_closure = 0
    for t in candidates():
        if t.expr in have:
            continue
        if not np.isfinite(t.value(Xf, t.grid[len(t.grid) // 2])).any():
            continue
        vocab.append(t)
        have.add(t.expr)
        added.append(t.expr)
        if not t.source.endswith(tuple(f"_x{f}" for f in features)):
            n_llm += 1
        else:
            n_closure += 1
        if n_llm >= 6 and n_closure >= 10:
            break
    return added


def _cap_vocab(task, vocab, Xf, best_s=None):
    """Keep the active library bounded while retaining base and useful terms."""
    if len(vocab) <= MAX_VOCAB:
        return
    keep = [t for t in vocab if t.source == "base"]
    seen = {t.expr for t in keep}
    if best_s:
        for expr in best_s.get("terms", []):
            for t in vocab:
                if t.expr == expr and expr not in seen:
                    keep.append(t); seen.add(expr)
    target = task.y[task.fit]
    if best_s is not None:
        try:
            target = target - np.asarray(predictor(task, best_s)({k: v[task.fit] for k, v in task.X.items()}), float)
        except Exception:
            pass
    scored = []
    for i, t in enumerate(vocab):
        if t.expr in seen:
            continue
        try:
            z = np.asarray(t.value(Xf, t.grid[len(t.grid) // 2]), float)
            m = np.isfinite(z) & np.isfinite(target)
            if m.sum() < 2:
                continue
            a, b = z[m] - z[m].mean(), target[m] - target[m].mean()
            den = np.linalg.norm(a) * np.linalg.norm(b)
            scored.append((-(abs(float(a @ b / den)) if den else 0.0), i, t))
        except Exception:
            continue
    for _, _, t in sorted(scored):
        if len(keep) >= MAX_VOCAB:
            break
        keep.append(t)
    vocab[:] = keep[:MAX_VOCAB]


def _select_best_struct(task, verdict: str, chosen: list, S: list):
    """Pick a representative structure from the unified candidate pool."""
    if chosen:
        return certified(chosen, features=task.features)
    if not S:
        return None
    valid = [s for s in S if np.isfinite(s.get("rho", float("inf")))]
    pool = valid if valid else S
    return min(pool, key=lambda s: (float(s.get("rho", float("inf"))), len(s.get("terms", [])), float(s.get("val_nmse", float("inf")))))


def _enrich_struct(task, s: dict) -> dict:
    """Attach rendered formula, validation NMSE, and used_features to a structure record."""
    if s is None:
        return None
    out = dict(s)
    f_str = struct_formula(task, s)
    out["formula"] = f_str
    if "used_features" not in out:
        try:
            e, _ = parse_sympy(f_str, task.features)
            out["used_features"] = [f for f in task.features if f in {str(sym) for sym in e.free_symbols}]
        except Exception:
            out["used_features"] = []
    if "val_nmse" not in out or not np.isfinite(out["val_nmse"]):
        try:
            Xv = {k: v[task.val] for k, v in task.X.items()}
            pred = np.broadcast_to(np.asarray(predictor(task, s)(Xv), float), (len(task.val),))
            out["val_nmse"] = nmse(pred, task.y[task.val]) if np.isfinite(pred).all() else float("inf")
        except Exception:
            out["val_nmse"] = float("inf")
    return out


def _struct_summary(task, s: dict) -> dict:
    if s is None:
        return None
    s = _enrich_struct(task, s)
    terms_meta = []
    if not s.get("fixed"):
        ts = terms_of(task, s)
        for t, p, c in zip(ts, s["params"], s["coef"][1:]):
            terms_meta.append({
                "term": t.expr,
                "params": dict(zip(t.params, map(float, p))),
                "lower": list(t.lower),
                "upper": list(t.upper),
                "coef": float(c),
                "source": "base",
            })
        if len(s.get("sources", [])) == len(terms_meta):
            for tm, src in zip(terms_meta, s["sources"]):
                tm["source"] = src
    return {
        "formula": s["formula"],
        "transform": s.get("transform", "identity"),
        "fixed": bool(s.get("fixed", False)),
        "terms": terms_meta,
        "term_exprs": list(s.get("terms", [])),
        "rho": float(s["rho"]),
        "admissible": s.get("admissible"),
        "val_nmse": float(s.get("val_nmse", float("inf"))),
        "complexity": ast_complexity(s["formula"], task.features),
        "used_features": list(s.get("used_features", [])),
    }


def _transform_weights(task, tr, spec: ErrorSpec):
    """Compute fit+val-only transform target and 1/tau_z weights (never reading task.cert)."""
    target_y = tr.forward(task.X, task.y)
    if not (np.isfinite(target_y[task.fit]).all() and np.isfinite(target_y[task.val]).all()):
        return None, None
    fv_idx = np.sort(np.concatenate([task.fit, task.val]))
    Xfv = {k: v[fv_idx] for k, v in task.X.items()}
    yfv = task.y[fv_idx]
    tau_z_fv = tr.propagate_tau(Xfv, yfv, spec)
    weights = np.ones(len(task.y), dtype=float)
    weights[fv_idx] = 1.0 / np.maximum(tau_z_fv, 1e-300)
    return target_y, weights


def basis_terms(a) -> list:
    """Term list of an assembly for inclusion-minimality, with "1" for a nonzero intercept."""
    return [t.expr for t in a.terms] + (["1"] if float(a.coef[0]) != 0.0 else [])


def zero_intercept(task, a, target_y=None, sample_weights=None):
    """Refit the linear coefficients of `a` on the fit rows with the intercept fixed at 0 (same parameters)."""
    rows = task.fit
    y = (task.y if target_y is None else target_y)[rows]
    A = a.design({k: v[rows] for k, v in task.X.items()})
    w = None if sample_weights is None else sample_weights[rows]
    if not (np.isfinite(A).all() and np.isfinite(y).all()):
        return None
    c = _scaled_lstsq(A, y, w)
    b = dataclasses.replace(a, coef=np.concatenate([[0.0], c]))
    b.formula = render(b)
    return b


def _prune_transform_assembly(task, assembly, tr, target_y, weights, search_rows, spec: ErrorSpec, Xv: dict,
                              deadline: float = None) -> list:
    """Inclusion-minimal reduction in transformed z-space, verified in original (x, y) space.

    The intercept is removable like any term: each step tries dropping one term (keeping the intercept
    state) and, when the intercept is nonzero, dropping the intercept.
    """
    reduced = []
    cur = assembly
    seen = {frozenset(basis_terms(cur))}
    while len(cur.terms) > 1 or float(cur.coef[0]) != 0.0:
        if deadline is not None and time.monotonic() >= deadline:
            break
        best_next = None
        best_entry = None
        has_c0 = float(cur.coef[0]) != 0.0
        options = list(range(len(cur.terms))) if len(cur.terms) > 1 else []
        if has_c0:
            options.append("1")
        for i in options:
            if deadline is not None and time.monotonic() >= deadline:
                break
            if i == "1":
                key = frozenset(t.expr for t in cur.terms)
                if key in seen:
                    continue
                seen.add(key)
                sub_a = zero_intercept(task, cur, target_y, weights)
            else:
                sub_terms = cur.terms[:i] + cur.terms[i + 1 :]
                sub_params = cur.params[:i] + cur.params[i + 1 :]
                key = frozenset([t.expr for t in sub_terms] + (["1"] if has_c0 else []))
                if key in seen:
                    continue
                seen.add(key)
                sub_a = refine(task, sub_terms, sub_params, target_y=target_y, sample_weights=weights, deadline=deadline)
                if sub_a is not None and not has_c0:
                    sub_a = zero_intercept(task, sub_a, target_y, weights)
            if sub_a is None:
                continue
            sub_a.formula = render(sub_a)
            try:
                orig_f = tr.invert_expr(sub_a.formula)
                yv_pred = tr.inverse_eval(Xv, sub_a.predict(Xv))
                val_err = nmse(yv_pred, task.y[task.val]) if np.isfinite(yv_pred).all() else float("inf")
            except Exception:
                continue
            chk = check_fixed_expr(
                task, orig_f, search_rows, transform_name=tr.name, structure_terms=basis_terms(sub_a),
                spec=spec, include_witness=False,
            )
            if chk["rho"] <= 1.0 and chk.get("admissible", True):
                entry = {
                    "transform": tr.name,
                    "formula": orig_f,
                    "terms": basis_terms(sub_a),
                    "val_nmse": float(val_err),
                    "_assembly": sub_a,
                    "_rho": float(chk["rho"]),
                }
                if best_entry is None or entry["_rho"] < best_entry["_rho"]:
                    best_entry = entry
                    best_next = sub_a
        if best_next is None:
            break
        reduced.append({k: v for k, v in best_entry.items() if not k.startswith("_")})
        cur = best_next
    return reduced


def _assemble_transforms(task, vocab, transforms, spec: ErrorSpec, search_rows: np.ndarray, top_m: int = 6,
                         deadline: float = None):
    """Build ONE subsampled Library and assemble across all requested transforms (with z-space pruning)."""
    sub_rows = fit_subsample_rows(task)
    X_sub = {k: v[sub_rows] for k, v in task.X.items()}
    lib = Library(vocab, X_sub, rows=sub_rows)
    if deadline is not None and time.monotonic() >= deadline:
        return [], [], lib, sub_rows
    if lib.A.shape[1] == 0:
        return [], [], lib, sub_rows
    Xv = {k: v[task.val] for k, v in task.X.items()}
    add_out, fix_out = [], []
    for tr in transforms:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if tr.is_identity:
            assemblies = assemble_top(task, vocab, lib=lib, rows=sub_rows, transform_name="identity", top_m=top_m,
                                      deadline=deadline)
            add_out.extend(assemblies)
            continue
        target_y, weights = _transform_weights(task, tr, spec)
        if target_y is None:
            continue


        fv_idx = np.sort(np.concatenate([task.fit, task.val]))
        z_fit = np.asarray(target_y[fv_idx], float)
        if np.isfinite(z_fit).all() and len(z_fit):
            c0 = float(np.median(z_fit))
            try:
                orig_const = tr.invert_expr(repr(c0))
                fix_out.append({
                    "transform": tr.name,
                    "formula": orig_const,
                    "terms": ["1"] if c0 != 0.0 else [],
                    "val_nmse": float(nmse(tr.inverse_eval(Xv, np.full(len(task.val), c0)), task.y[task.val])),
                })
            except Exception:
                pass
        assemblies = assemble_top(
            task,
            vocab,
            lib=lib,
            rows=sub_rows,
            target_y=target_y,
            sample_weights=weights,
            transform_name=tr.name,
            top_m=top_m,
            deadline=deadline,
        )
        for a in assemblies:
            try:
                orig_formula = tr.invert_expr(a.formula)
                zv = a.predict(Xv)
                yv_pred = tr.inverse_eval(Xv, zv)
                val_err = nmse(yv_pred, task.y[task.val]) if np.isfinite(yv_pred).all() else float("inf")
            except Exception:
                continue
            if np.isfinite(val_err):
                entry = {
                    "transform": tr.name,
                    "formula": orig_formula,
                    "terms": basis_terms(a),
                    "val_nmse": float(val_err),
                }
                fix_out.append(entry)

                if len(entry["terms"]) > 1:
                    chk = check_fixed_expr(
                        task, orig_formula, search_rows, transform_name=tr.name,
                        structure_terms=entry["terms"], spec=spec, include_witness=False,
                    )
                    if chk["rho"] <= 1.0 and chk.get("admissible", True):
                        fix_out.extend(
                            _prune_transform_assembly(task, a, tr, target_y, weights, search_rows, spec, Xv,
                                                       deadline=deadline)
                        )
    return add_out, fix_out, lib, sub_rows


def _verify_with_competitors(task, vocab, transforms, lib, sub_rows, additive_pool, fixed_pool, search_rows,
                             spec, check_cache, probe_X=None, deadline: float = None):
    """Run `certify_pool`; whenever a candidate looks uniquely certified, expand competitors across
    BOTH original space (`identity`) AND every active transform space before confirming certification.
    """
    if deadline is not None and time.monotonic() >= deadline:
        return "abstain: timeout", [], []
    verdict, chosen, S = certify_pool(
        task, additive_pool, fixed_pool, search_rows, spec=spec, cache=check_cache,
        probe_X=probe_X, deadline=deadline,
    )
    if verdict == "certify" and deadline is not None and time.monotonic() >= deadline:
        return "abstain: timeout", chosen, S
    if verdict == "certify" and lib is not None and lib.A.shape[1] > 0:
        added_any = False
        incomplete = False

        comp_id = competitors(task, vocab, lib=lib, rows=sub_rows, deadline=deadline)
        if deadline is not None and time.monotonic() >= deadline:
            incomplete = True
        if comp_id:
            def _ref_id(t_obj, ts, ps, sample_weights=None):
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                return refine(t_obj, ts, ps, sample_weights=sample_weights, deadline=deadline)
            collapsed_id = []
            for a in comp_id:
                if deadline is not None and time.monotonic() >= deadline:
                    incomplete = True
                    break
                c = collapse_degeneracies(task, a, vocab, _ref_id)
                collapsed_id.append(c)
            additive_pool.extend(collapsed_id)
            added_any = True

        Xv = {k: v[task.val] for k, v in task.X.items()}
        for tr in transforms:
            if deadline is not None and time.monotonic() >= deadline:
                incomplete = True
                break
            if tr.is_identity:
                continue
            target_y, weights = _transform_weights(task, tr, spec)
            if target_y is None:
                continue
            comp_tr = competitors(
                task, vocab, top=6, kmax=4, lib=lib, rows=sub_rows, target_y=target_y,
                sample_weights=weights, deadline=deadline,
            )
            if deadline is not None and time.monotonic() >= deadline:
                incomplete = True
            for a in comp_tr:
                if deadline is not None and time.monotonic() >= deadline:
                    incomplete = True
                    break
                def _ref_tr(t_obj, ts, ps, sample_weights=None):
                    if deadline is not None and time.monotonic() >= deadline:
                        return None
                    return refine(t_obj, ts, ps, target_y=target_y, sample_weights=sample_weights, deadline=deadline)
                a = collapse_degeneracies(task, a, vocab, _ref_tr, sample_weights=weights)
                a.formula = render(a)
                try:
                    orig_f = tr.invert_expr(a.formula)
                    yv_pred = tr.inverse_eval(Xv, a.predict(Xv))
                    val_err = nmse(yv_pred, task.y[task.val]) if np.isfinite(yv_pred).all() else float("inf")
                except Exception:
                    continue
                if np.isfinite(val_err):
                    fixed_pool.append({
                        "transform": tr.name,
                        "formula": orig_f,
                        "terms": basis_terms(a),
                        "val_nmse": float(val_err),
                    })
                    added_any = True
                    if len(basis_terms(a)) > 1:
                        chk = check_fixed_expr(
                            task, orig_f, search_rows, transform_name=tr.name,
                            structure_terms=basis_terms(a), spec=spec, include_witness=False,
                        )
                        if chk["rho"] <= 1.0 and chk.get("admissible", True):
                            fixed_pool.extend(
                                _prune_transform_assembly(task, a, tr, target_y, weights, search_rows, spec, Xv,
                                                           deadline=deadline)
                            )
        if added_any:
            verdict, chosen, S = certify_pool(
                task, additive_pool, fixed_pool, search_rows, spec=spec, cache=check_cache,
                probe_X=probe_X, deadline=deadline,
            )
        if incomplete or (deadline is not None and time.monotonic() >= deadline):
            if verdict == "certify":
                verdict = "abstain: timeout"
    return verdict, chosen, S


def solve(*args, **kwargs):
    """Run the unified Verification-First SR-Cert loop for one task with clean cache isolation."""
    clear_caches()
    try:
        return _solve_impl(*args, **kwargs)
    finally:
        clear_caches()


def _solve_impl(
    task,
    out_dir: Path = None,
    client=None,
    rounds: int = 5,
    per_round: int = 6,
    table_kind: str = "generic",
    *,
    proposer: Proposer = None,
    spec: ErrorSpec = None,
    use_prior_transforms: bool = True,
    allow_llm_transforms: bool = None,
    use_polish: bool = True,
    top_m: int = 6,
    prove_best_falsification: bool = True,
    missing_var_hint: str = "neutral",
    anonymize: bool = False,
    include_description: bool = True,
    symmetry_hint: bool = False,
    task_timeout: float = 600.0,
):
    """Run the unified Verification-First SR-Cert loop for one task.

    Accepts either `proposer` (a `Proposer` instance) or `client` (wrapped in `LLMProposer`).
    Returns `(final_formula_or_None, log_dict)`.
    """
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    deadline = t0 + max(float(task_timeout), 0.0)
    timed_out = False
    def expired():
        return time.monotonic() >= deadline
    if allow_llm_transforms is None:
        allow_llm_transforms = use_prior_transforms
    if proposer is None and client is not None:
        proposer = LLMProposer(
            client,
            per_round=per_round,
            missing_var_hint=missing_var_hint,
            anonymize=anonymize,
            include_description=include_description,
            symmetry_hint=symmetry_hint,
        )

    search_rows = _search_rows(task)
    spec = spec or ErrorSpec.from_task(task, rows=search_rows)
    fv_idx = np.sort(np.concatenate([task.fit, task.val]))
    search_probe_X = {k: v[fv_idx] for k, v in task.X.items()}
    Xf = {k: v[task.fit] for k, v in task.X.items()}
    yf = task.y[task.fit]
    vocab = table(table_kind, task.features, Xf)
    _cap_vocab(task, vocab, Xf)
    transforms = (
        prior_transforms(task.features, Xf, yf, task.target)
        if use_prior_transforms
        else [identity_transform(task.features)]
    )

    tried_terms = []
    tried_transforms = [tr.name for tr in transforms]
    additive_pool, fixed_pool = [], []
    check_cache = {}


    a0, f0, lib0, sub_rows0 = _assemble_transforms(
        task, vocab, transforms, spec, search_rows, top_m=top_m, deadline=deadline
    )
    additive_pool.extend(a0)
    fixed_pool.extend(f0)
    verdict, chosen, S = _verify_with_competitors(
        task, vocab, transforms, lib0, sub_rows0, additive_pool, fixed_pool, search_rows, spec, check_cache,
        probe_X=search_probe_X, deadline=deadline,
    )
    levels = decide_levels(task, S, probe_X=search_probe_X)
    best_s = _enrich_struct(task, levels["representative"] or _select_best_struct(task, verdict, chosen, S))

    def _round_record(round_no, started, *, added_terms=None, added_transforms=None, prop=None):
        b = _struct_summary(task, best_s)
        u = (prop.usage if prop is not None else {}) or {}
        return {
            "round": round_no,
            "round_seconds": round(time.monotonic() - started, 3),
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "llm_usage": {
                "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(u.get("completion_tokens", 0) or 0),
                "total_tokens": int(u.get("total_tokens", 0) or 0),
                "calls": 1 if prop is not None else 0,
                "seconds": float(u.get("seconds", 0.0) or 0.0),
            },
            "vocab_size": len(vocab),
            "added_terms": list(added_terms or []),
            "added_transforms": list(added_transforms or []),
            "n_consistent": int(sum(1 for x in S if x.get("rho", float("inf")) <= 1.0)),
            "n_minimal_consistent": len(levels.get("minimal", [])),
            "function_verdict": levels.get("function_verdict"),
            "structure_verdict": levels.get("structure_verdict"),
            "best_formula": b.get("formula") if b else None,
            "best_rho": b.get("rho") if b else float("inf"),
            "best_val_nmse": b.get("val_nmse") if b else float("inf"),
            "cert_passed": None,
            "cert_rho": None,
        }

    log = {
        "rule_version": RULE_VERSION,
        "certification_scope": "fitted_witness_pool",
        "structure_relation": "transform_and_declared_basis",
        "task": task.name,
        "table": table_kind,
        "ablation": {
            "missing_var_hint": missing_var_hint,
            "anonymize": bool(anonymize),
            "include_description": bool(include_description),
            "symmetry_hint": bool(symmetry_hint),
            "use_prior_transforms": bool(use_prior_transforms),
            "allow_llm_transforms": bool(allow_llm_transforms),
            "use_polish": bool(use_polish),
        },
        "error_spec": {
            "storage": spec.storage,
            "noise_kind": spec.noise_kind,
            "noise_rel": spec.noise_rel,
            "noise_abs": spec.noise_abs,
        },
        "rounds": [],
    }
    log["rounds"].append(_round_record(0, t0))
    timed_out = expired()

    decided = (0, verdict, chosen, S, levels, best_s)

    calls, usage = 0, []
    llm_stop_reason = None
    stable_function_rounds = 1 if levels.get("function_verdict") == "certify_function" else 0
    for r in range(1, rounds + 1):
        if proposer is None:
            break
        if expired():
            timed_out = True
            break


        if calls >= 1 and levels["structure_verdict"] == "certify_structure":
            break
        if calls >= 1 and stable_function_rounds >= 2:
            break
        round_started = time.monotonic()
        propose_started = round_started
        try:
            prop = proposer.propose(
                task, verdict, best_s, vocab, tried_terms, tried_transforms, r,
                archive_dir=(out_dir / "calls") if out_dir is not None else None,
                deadline=deadline,
            )
        except LLMResponseError as exc:
            failed_usage = dict(exc.usage, seconds=float(time.monotonic() - propose_started))
            calls += 1
            usage.append(failed_usage)
            llm_stop_reason = exc.reason
            rec = _round_record(r, round_started)
            rec.update(error=exc.reason, finish_reason=exc.finish_reason, parse_errors=exc.details,
                       llm_usage={**failed_usage, "calls": 1})
            log["rounds"].append(rec)
            break
        except RuntimeError as exc:
            propose_seconds = time.monotonic() - propose_started
            if expired():
                timed_out = True
                log["rounds"].append({"round": r, "error": str(exc)})
                break
            if calls == 0:
                raise
            log["rounds"].append({"round": r, "error": str(exc)})
            break
        propose_seconds = time.monotonic() - propose_started
        calls += 1
        prop.usage = dict(prop.usage or {})
        prop.usage["seconds"] = float(propose_seconds)
        if prop.usage:
            usage.append(prop.usage)

        added_terms = _add_proposed_terms(task, vocab, prop.terms, Xf, best_s, r)
        _cap_vocab(task, vocab, Xf, best_s)
        tried_terms.extend([t.expr for t in prop.terms])

        added_transforms = []
        if allow_llm_transforms:
            have_tr = {tr.expr_str for tr in transforms}
            for tr in prop.transforms:
                if tr.expr_str not in have_tr:
                    transforms.append(tr)
                    have_tr.add(tr.expr_str)
                    added_transforms.append(tr.name)
                    tried_transforms.append(tr.name)

        if added_terms or added_transforms:
            run_trs = transforms if added_terms else [tr for tr in transforms if tr.name in added_transforms]
            ar, fr, libr, sub_rowsr = _assemble_transforms(
                task, vocab, run_trs, spec, search_rows, top_m=top_m, deadline=deadline
            )
            additive_pool.extend(ar)
            fixed_pool.extend(fr)
            if expired():
                timed_out = True
                break
            verdict, chosen, S = _verify_with_competitors(
                task, vocab, transforms, libr, sub_rowsr, additive_pool, fixed_pool, search_rows, spec, check_cache,
                probe_X=search_probe_X, deadline=deadline,
            )
            if verdict == "abstain: timeout":
                timed_out = True
                break
            levels = decide_levels(task, S, probe_X=search_probe_X)
            best_s = _enrich_struct(task, levels["representative"] or _select_best_struct(task, verdict, chosen, S))
        stable_function_rounds = stable_function_rounds + 1 if levels.get("function_verdict") == "certify_function" else 0

        rec = _round_record(r, round_started, added_terms=added_terms, added_transforms=added_transforms, prop=prop)
        rec.update({"proposed": [t.expr for t in prop.terms], "added": added_terms, "parse_errors": prop.parse_errors,
                    "vocab": len(vocab), "transforms": [tr.name for tr in transforms],
                    **{k: levels[k] for k in DECISION_FIELDS}, "best": _struct_summary(task, best_s)})
        log["rounds"].append(rec)
        decided = (r, verdict, chosen, S, levels, best_s)
        if not prop.terms and not prop.transforms:
            log["stop_reason"] = "no_proposals"
            break
        if expired():
            timed_out = True
            break

    decided_round, verdict, chosen, S, levels, best_s = decided
    levels = dict(levels)
    if verdict == "abstain: timeout":
        for k in ("verdict", "function_verdict", "structure_verdict"):
            levels[k] = verdict


    pre_polish_best = best_s
    final_formula = best_s["formula"] if best_s is not None else None
    polished_info = None
    if expired():
        timed_out = True
    if final_formula is not None and use_polish and not timed_out:
        polish_started = time.monotonic()
        use_alarm = hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _polish_expired)
        try:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, max(deadline - time.monotonic(), 1e-6))
            polished_expr, pol_chk = symbolic_polish(
                task,
                final_formula,
                search_rows,
                spec=spec,
                limit=1.0,
                preserve_equivalence=(verdict == "certify"),
                probe_X=search_probe_X,
            )
            if polished_expr != final_formula:
                import sympy as sp
                from .vocab import parse_sympy
                before, _ = parse_sympy(final_formula, task.features)
                after, _ = parse_sympy(polished_expr, task.features)
                basis_preserved = bool(sp.cancel(before - after) == 0)
                if basis_preserved or verdict != "certify":
                    final_formula = polished_expr
                    declared_basis = sorted(basis(best_s)) if basis_preserved else [polished_expr]
                    best_s = dict(best_s)
                    best_s["fixed"] = True
                    best_s["formula"] = polished_expr
                    best_s["terms"] = declared_basis
                    best_s["rho"] = float(pol_chk["rho"])
                    best_s["admissible"] = bool(pol_chk.get("admissible", True))
                    if not basis_preserved:
                        best_s["transform"] = "polished_expression"
                    polished_info = {"polished": True, "rho": float(pol_chk["rho"]),
                                     "basis_preserved": basis_preserved}
            if not use_alarm and expired():
                raise _PolishDeadline()
        except _PolishDeadline:
            timed_out = True
            best_s = pre_polish_best
            final_formula = best_s["formula"]
            polished_info = {"polished": False, "status": "timeout",
                             "seconds": time.monotonic() - polish_started}
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_handler)


    cert_info = None
    farkas_proof = None
    deg = support_degenerate(task)
    if final_formula is not None:
        fixed_cert_chk = check_fixed_expr(task, final_formula, task.cert, spec=spec, include_witness=False)
        struct_cert_chk = check_structure_on_rows(
            task, pre_polish_best or best_s, task.cert, final_formula=final_formula, spec=spec,
        )
        cert_info = {
            "cert_rho": float(fixed_cert_chk["rho"]),
            "cert_admissible": bool(fixed_cert_chk["admissible"]),
            "fixed_cert_rho": float(fixed_cert_chk["rho"]),
            "fixed_cert_admissible": bool(fixed_cert_chk["admissible"]),
            "struct_cert_rho": struct_cert_chk["cert_rho"],
            "struct_cert_admissible": struct_cert_chk["cert_admissible"],
            "cert_interval": struct_cert_chk["cert_interval"],
        }
        Xc = {k: v[task.cert] for k, v in task.X.items()}
        try:
            pred_c = np.broadcast_to(np.asarray(predictor(task, {"fixed": True, "formula": final_formula})(Xc), float), (len(task.cert),))
            cert_nmse = nmse(pred_c, task.y[task.cert]) if np.isfinite(pred_c).all() else float("inf")
        except Exception:
            cert_nmse = float("inf")
        cert_info["cert_nmse"] = float(cert_nmse)
        if not (cert_info["cert_rho"] <= 1.0 and cert_info["cert_admissible"]):
            if levels.get("function_verdict") == "certify_function":
                verdict = "abstain: failed held-out cert check"
                for k in ("verdict", "function_verdict", "structure_verdict"):
                    levels[k] = verdict
            elif levels.get("structure_verdict") == "certify_structure":
                levels["structure_verdict"] = "abstain: failed held-out cert check"
        elif not (cert_info["struct_cert_rho"] <= 1.0 and cert_info["struct_cert_admissible"]):
            if levels.get("structure_verdict") == "certify_structure":
                levels["structure_verdict"] = "abstain: failed held-out cert check"

        if (
            prove_best_falsification
            and verdict == "abstain: none consistent"
            and pre_polish_best is not None
            and not pre_polish_best.get("fixed")
            and "coef" in pre_polish_best
            and all(len(p) == 0 for p in pre_polish_best.get("params", []))
        ):
            Xs, ys = rows_view(task, search_rows)
            ts = terms_of(task, pre_polish_best)
            V, E = term_errors(ts, [tuple(p) for p in pre_polish_best["params"]], Xs, spec)
            if finite(V, E):
                farkas_proof = prove_infeasible_orthants(V, E, ys, spec, include_intercept=True, deadline=deadline)

    final_summary = _struct_summary(task, best_s) if best_s is not None else None
    if final_summary is not None and cert_info is not None:
        final_summary["cert_nmse"] = cert_info["cert_nmse"]
        final_summary["cert_rho"] = cert_info["cert_rho"]


    persisted_pool = []
    for s in sorted(S, key=lambda x: float(x.get("rho", float("inf"))))[:24]:
        f_s = struct_formula(task, s)
        if f_s is None:
            continue
        persisted_pool.append({
            "transform": s.get("transform", "identity"),
            "fixed": bool(s.get("fixed", False)),
            "terms": list(s.get("terms", [])),
            "formula": f_s,
            "lower": s.get("lower"),
            "upper": s.get("upper"),
            "rho": float(s["rho"]),
            "admissible": s.get("admissible"),
        })

    log.update(
        **{k: levels[k] for k in DECISION_FIELDS},
        unresolved_candidates=int(levels.get("unresolved_candidates", 0)),
        support_degenerate=bool(deg),
        transforms=[tr.name for tr in transforms],
        final=final_summary,
        minimal_consistent=[_struct_summary(task, s) for s in levels["minimal"]],
        candidates_pool=persisted_pool,
        polished=polished_info,
        polish_revision=POLISH_REVISION,
        farkas_proof=farkas_proof,
        certification=cert_info,
        llm_calls=calls,
        usage=usage,
        seconds=round(time.monotonic() - t0, 2),
        status="llm_stopped" if llm_stop_reason else "timeout" if timed_out else "ok",
        llm_stop_reason=llm_stop_reason,
        response_policy="stop_on_unusable_v1",
        decided_round=int(decided_round),
        task_timeout=float(task_timeout),
        total_prompt_tokens=int(sum(int(u.get("prompt_tokens", 0) or 0) for u in usage)),
        total_completion_tokens=int(sum(int(u.get("completion_tokens", 0) or 0) for u in usage)),
        total_tokens=int(sum(int(u.get("total_tokens", 0) or 0) for u in usage)),
        n_features=len(task.features),
        support_type="degenerate" if deg else "full",
        degenerate=bool(deg),
        exact_on_val=(verdict == "certify"),
    )
    if cert_info is not None and log["rounds"]:
        log["rounds"][-1]["cert_passed"] = bool(cert_info["cert_rho"] <= 1.0 and cert_info["cert_admissible"])
        log["rounds"][-1]["cert_rho"] = cert_info["cert_rho"]
    return final_formula, log
