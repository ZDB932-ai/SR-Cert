"""M2 Degeneracy Collapse and M5 Post-Assembly Symbolic Polishing.

- collapse_degeneracies: detects parametric terms collapsing to simpler parameter-free equivalents
  (near-simple rational exponents, k -> 0, or collinearity |corr| > 1 - 1e-5 with base terms).
- symbolic_polish: prunes tiny floating constants, tests snapping near-rational numbers p/q
  (|p|, q <= 6), and simplifies with SymPy, strictly gated by `check_fixed_expr` rho
  (and optionally `same_function` equivalence when pre-polish candidate is already certified).
"""
from fractions import Fraction
import numpy as np
import sympy as sp
from .vocab import ast_complexity, make_term, parse_sympy, to_engine

SIMPLE_RATIONALS = sorted(
    {
        Fraction(p, q)
        for q in range(1, 7)
        for p in range(-6 * q, 6 * q + 1)
        if abs(p) <= 6 and (p != 0 or q == 1)
    },
    key=lambda f: (f.denominator, abs(f.numerator)),
)

M2_EXPONENTS = (
    Fraction(-3, 2), Fraction(-1, 1), Fraction(-2, 3), Fraction(-1, 2),
    Fraction(-1, 3), Fraction(0, 1), Fraction(1, 3), Fraction(1, 2),
    Fraction(2, 3), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(3, 1),
)
M2_TOL = 1e-4
M2_ARG_LIMIT = 1e-3


def _find_simple_substitute(task, term, param, base_terms, Xf):
    """Return candidate parameter-free replacement Terms (or None for drop) if `term` is degenerate."""
    subs = []
    if not term.params:
        return subs
    val = term.value(Xf, param)
    if not np.isfinite(val).all():
        return subs
    if float(np.std(val)) < 1e-12:
        return [None]


    for p_name, p_val in zip(term.params, param):
        for frac in SIMPLE_RATIONALS:
            if abs(float(p_val) - float(frac)) <= M2_TOL and len(term.params) == 1:
                try:
                    e = term._sym.subs(sp.Symbol(p_name, real=True), sp.Rational(frac.numerator, frac.denominator))
                    e = sp.simplify(e)
                    if e.free_symbols & {sp.Symbol(f, real=True) for f in task.features}:
                        subs.append(make_term(to_engine(e), task.features, source="collapsed"))
                    else:
                        subs.append(None)
                except Exception:
                    pass
                break


    if len(term.params) == 1:
        p_name, p_val = term.params[0], float(param[0])
        try:
            ps = sp.Symbol(p_name, real=True)
            sym = term._sym if term._sym is not None else sp.sympify(term.expr, locals=term._locals)
            for node in sp.preorder_traversal(sym):
                if not isinstance(node, sp.Function) or node.func not in (sp.exp, sp.sin, sp.cos):
                    continue
                arg = node.args[0]
                if ps not in arg.free_symbols:
                    continue
                u_expr = sp.diff(arg, ps)
                if u_expr.has(ps) or sp.count_ops(arg) > 80:
                    continue
                try:
                    if sp.simplify(arg - ps * u_expr) != 0:
                        continue
                except Exception:
                    continue
                try:
                    u_term = make_term(to_engine(u_expr), task.features, source="collapsed")
                    uv = u_term.value(Xf, ())
                except Exception:
                    continue
                if np.isfinite(uv).all() and abs(p_val) * float(np.max(np.abs(uv))) < M2_ARG_LIMIT:
                    if node == sym:
                        if node.func is sp.cos:
                            subs.append(None)
                        else:
                            subs.append(u_term)
                    else:


                        one = sym.subs(node, sp.Integer(1))
                        linear = sym.subs(node, u_expr)
                        for replacement in (one, linear):
                            try:
                                subs.append(make_term(to_engine(replacement), task.features, source="collapsed"))
                            except Exception:
                                pass
                    break
            for node in sp.preorder_traversal(sym):
                if not isinstance(node, sp.Pow) or node.exp != ps:
                    continue
                log_expr = sp.log(node.base)
                try:
                    log_term = make_term(to_engine(log_expr), task.features, source="collapsed")
                    lv = log_term.value(Xf, ())
                except Exception:
                    continue
                if abs(p_val) < M2_ARG_LIMIT and np.isfinite(lv).all():
                    if node == sym:
                        subs.append(log_term)
                    else:
                        for replacement in (sym.subs(node, sp.Integer(1)), sym.subs(node, log_expr)):
                            try:
                                subs.append(make_term(to_engine(replacement), task.features, source="collapsed"))
                            except Exception:
                                pass
                    break
        except Exception:
            pass


    v_centered = val - val.mean()
    v_norm = float(np.linalg.norm(v_centered))
    if v_norm > 0.0:
        v_unit = v_centered / v_norm
        for bt in base_terms:
            if bt.params or bt.expr == term.expr:
                continue
            bv = bt.value(Xf, ())
            bc = bv - bv.mean()
            bn = float(np.linalg.norm(bc))
            if bn > 0.0 and abs(float(v_unit @ (bc / bn))) > 1.0 - 1e-5:
                subs.append(bt)

    out, seen = [], set()
    for s in subs:
        key = None if s is None else s.expr
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def collapse_degeneracies(task, assembly, vocab, refine_fn, sample_weights=None):
    """Iteratively replace degenerate parametric terms with simpler parameter-free equivalents."""
    if assembly is None or not assembly.terms:
        return assembly
    Xf = {k: v[task.fit] for k, v in task.X.items()}
    base_paramfree = [t for t in vocab if not t.params]

    cur = assembly
    for _ in range(len(cur.terms) + 1):
        improved = False
        for i, (term, param) in enumerate(zip(cur.terms, cur.params)):
            if not term.params:
                continue
            subs = _find_simple_substitute(task, term, param, base_paramfree, Xf)
            have = {t.expr for j, t in enumerate(cur.terms) if j != i}
            for sub in subs:
                if sub is None:
                    if len(cur.terms) == 1:
                        continue
                    new_terms = cur.terms[:i] + cur.terms[i + 1 :]
                    new_params = cur.params[:i] + cur.params[i + 1 :]
                else:
                    if sub.expr in have:
                        continue
                    new_terms = cur.terms[:i] + [sub] + cur.terms[i + 1 :]
                    new_params = cur.params[:i] + [()] + cur.params[i + 1 :]
                cand = refine_fn(task, new_terms, new_params, sample_weights=sample_weights)
                if cand is None:
                    continue
                if cand.val_nmse <= max(3.0 * cur.val_nmse, 1e-13):
                    Xv = {k: v[task.val] for k, v in task.X.items()}
                    Xtr = {k: v[task.fit] for k, v in task.X.items()}
                    with np.errstate(all="ignore"):
                        old_finite = np.isfinite(cur.predict(Xtr)).all() and np.isfinite(cur.predict(Xv)).all()
                        new_finite = np.isfinite(cand.predict(Xtr)).all() and np.isfinite(cand.predict(Xv)).all()
                    if old_finite and not new_finite:
                        continue
                    cur = cand
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return cur


def _snap_number(val: float, tol: float = 5e-4):
    if abs(val) < 1e-10:
        return sp.Integer(0)
    for frac in SIMPLE_RATIONALS:
        fv = float(frac)
        if abs(val - fv) <= tol * max(1.0, abs(fv)):
            return sp.Rational(frac.numerator, frac.denominator)
    return None


def symbolic_polish(
    task,
    expr_str: str,
    rows: np.ndarray,
    *,
    spec=None,
    limit: float = 1.0,
    preserve_equivalence: bool = False,
    probe_X=None,
) -> tuple:
    """M5: prune tiny constants, snap near-rationals, and simplify, gated by `check_fixed_expr`.

    When `preserve_equivalence=True` (e.g. for an already certified formula), only accepts a polished
    expression if it remains `rho <= limit`, `admissible=True`, AND agrees with the original expression
    under `certify.same_function` on the probe panels so the verdict never goes stale.
    Returns (polished_expr, polished_check_dict).
    """
    from .certify import check_fixed_expr, predictor, same_function
    from .probes import probes

    init_chk = check_fixed_expr(task, expr_str, rows, transform_name="polished", spec=spec, include_witness=False)
    try:
        e, _ = parse_sympy(expr_str, task.features)
    except Exception:
        return expr_str, init_chk

    panels = None
    ref_preds = None
    if preserve_equivalence:
        panels = probes(task.X if probe_X is None else probe_X)
        f0 = predictor(task, init_chk)
        with np.errstate(all="ignore"):
            ref_preds = {
                k: np.broadcast_to(np.asarray(f0(Xp), float), (len(next(iter(Xp.values()))),))
                for k, Xp in panels.items()
            }

    def _n_floats(sym_expr):
        return len(sym_expr.atoms(sp.Float))

    best_expr = expr_str
    best_chk = init_chk
    best_rho = float(init_chk["rho"])
    best_comp = ast_complexity(expr_str, task.features)
    best_floats = _n_floats(e)

    def _try(sym_expr):
        nonlocal best_expr, best_chk, best_rho, best_comp, best_floats
        try:
            s = to_engine(sym_expr)
            chk = check_fixed_expr(task, s, rows, transform_name="polished", spec=spec, include_witness=False)
            r = float(chk["rho"])
            if not np.isfinite(r):
                return
            comp = ast_complexity(s, task.features)
            nf = _n_floats(sym_expr)
            if preserve_equivalence:
                if not (r <= limit and chk.get("admissible", True)):
                    return
                if not ((nf, comp, r) < (best_floats, best_comp, best_rho)):
                    return
            elif best_rho <= limit:
                if not (r <= limit and chk.get("admissible", True)):
                    return
                if not ((nf, comp, r) < (best_floats, best_comp, best_rho)):
                    return
            else:
                if not (r <= 1.05 * best_rho and ((nf, comp) < (best_floats, best_comp) or r < 0.99 * best_rho)):
                    return
            if preserve_equivalence and panels is not None:
                f_new = predictor(task, chk)
                with np.errstate(all="ignore"):
                    new_preds = {
                        k: np.broadcast_to(np.asarray(f_new(Xp), float), (len(next(iter(Xp.values()))),))
                        for k, Xp in panels.items()
                    }
                if not same_function(new_preds, ref_preds):
                    return
            best_expr, best_chk, best_rho, best_comp, best_floats = s, chk, r, comp, nf
        except Exception:
            pass


    tiny_subs = {f: sp.Integer(0) for f in e.atoms(sp.Float) if abs(float(f)) < 1e-9}
    if tiny_subs:
        try:
            pruned_e = e.subs(tiny_subs)
            if sp.count_ops(pruned_e) <= 120:
                pruned_e = sp.simplify(pruned_e)
            _try(pruned_e)
            e, _ = parse_sympy(best_expr, task.features)
        except Exception:
            pass


    e_cur = e
    all_snaps = {}
    for f in e_cur.atoms(sp.Float):
        snapped = _snap_number(float(f), tol=5e-4)
        if snapped is not None:
            all_snaps[f] = snapped
    if len(all_snaps) > 1:
        prev = best_expr
        _try(e_cur.subs(all_snaps))
        if best_expr != prev:
            e_cur, _ = parse_sympy(best_expr, task.features)

    for f in sorted(e_cur.atoms(sp.Float), key=lambda x: abs(float(x))):
        snapped = _snap_number(float(f), tol=5e-4)
        if snapped is not None:
            prev = best_expr
            _try(e_cur.subs(f, snapped))
            if best_expr != prev:
                e_cur, _ = parse_sympy(best_expr, task.features)


    try:
        if sp.count_ops(e_cur) <= 120:
            _try(sp.simplify(e_cur))
    except Exception:
        pass

    return best_expr, best_chk
