"""Reversible target transformations z = T(y, x) with first-order ErrorSpec propagation (M4).

Allows the additive assembler to discover multiplicative, reciprocal, and factor-peeled equations
(e.g., log|y|, 1/y, 1/y^2, y*x2) while final verification and certification always execute strictly
in the original (x, y) space via `sr_cert.certify.check_fixed_expr`.
"""
from dataclasses import dataclass
import re
import numpy as np
import sympy as sp
from .errorbound import ErrorSpec
from .vocab import FUNCS, NP_MODULES, to_engine

Y_CANON = "__Y__"
Z_CANON = "__Z__"


@dataclass
class TargetTransform:
    name: str
    expr_str: str
    inv_str: str
    features: tuple
    is_identity: bool = False
    _fwd_fn: object = None
    _inv_fn: object = None
    _dy_fn: object = None
    _dx_fns: dict = None
    _inv_sym: object = None
    _locals: dict = None

    def forward(self, X: dict, y: np.ndarray) -> np.ndarray:
        if self.is_identity:
            return np.asarray(y, dtype=float).copy()
        with np.errstate(all="ignore"):
            out = self._fwd_fn(y, *[X[k] for k in self.features])
        return np.broadcast_to(np.asarray(out, dtype=float), (len(y),)).copy()

    def inverse_eval(self, X: dict, z: np.ndarray) -> np.ndarray:
        if self.is_identity:
            return np.asarray(z, dtype=float).copy()
        with np.errstate(all="ignore"):
            out = self._inv_fn(z, *[X[k] for k in self.features])
        return np.broadcast_to(np.asarray(out, dtype=float), (len(z),)).copy()

    def invert_expr(self, z_expr_str: str) -> str:
        """Substitute z = z_expr_str into y = T^{-1}(z, x) without expanding huge exp(c) constants."""
        if self.is_identity:
            return z_expr_str
        z_sym = self._locals[Z_CANON]
        ze = sp.sympify(str(z_expr_str).replace("^", "**"), locals=self._locals)
        with sp.evaluate(False):
            ye = self._inv_sym.subs(z_sym, ze)
        return to_engine(ye)

    def propagate_tau(self, X: dict, y: np.ndarray, spec: ErrorSpec) -> np.ndarray:
        """First-order chain-rule propagation: tau_i(z) = |dT/dy|*dy_i + sum_k |dT/dx_k|*dx_ik."""
        if self.is_identity:
            return spec.delta_y(y)
        n = len(y)
        dy = spec.delta_y(y)
        dx = spec.delta_x(X)
        args = [y] + [X[k] for k in self.features]
        with np.errstate(all="ignore"):
            dT_dy = np.broadcast_to(np.asarray(self._dy_fn(*args), dtype=float), (n,))
            tau = np.abs(dT_dy) * dy
            for k, fn in self._dx_fns.items():
                dT_dx = np.broadcast_to(np.asarray(fn(*args), dtype=float), (n,))
                tau = tau + np.abs(dT_dx) * dx[k]
        finite = np.isfinite(tau)
        floor = float(np.median(tau[finite & (tau > 0)])) * 1e-6 if np.any(finite & (tau > 0)) else 1e-12
        return np.where(finite, np.maximum(tau, floor), 1e30)


def identity_transform(features) -> TargetTransform:
    return TargetTransform(
        name="identity",
        expr_str=Y_CANON,
        inv_str=Z_CANON,
        features=tuple(features),
        is_identity=True,
    )


def _normalize_target_symbol(expr: str, target_name: str, features) -> str:
    s = str(expr).replace("^", "**")
    if target_name and target_name not in features:
        s = re.sub(rf"\b{re.escape(target_name)}\b", Y_CANON, s)
    if "y" not in features:
        s = re.sub(r"\by\b", Y_CANON, s)
    return s


def _normalize_z_symbol(expr: str, features) -> str:
    s = str(expr).replace("^", "**")
    s = re.sub(r"\bz_out\b", Z_CANON, s)
    if "z" not in features:
        s = re.sub(r"\bz\b", Z_CANON, s)
    return s


def make_transform(
    expr_str: str,
    features,
    X_fit: dict,
    y_fit: np.ndarray,
    target_name: str = "y",
    inverse_str: str = None,
    name: str = None,
) -> TargetTransform:
    """Compile and numerically validate a reversible transform z = T(y, x) on fit data."""
    features = tuple(features)
    canon_fwd = _normalize_target_symbol(expr_str, target_name, features)
    loc = dict(FUNCS)
    loc.update({f: sp.Symbol(f, real=True) for f in features})
    y_sym = sp.Symbol(Y_CANON, real=True)
    z_sym = sp.Symbol(Z_CANON, real=True)
    loc[Y_CANON] = y_sym
    loc[Z_CANON] = z_sym

    fwd_sym = sp.sympify(canon_fwd, locals=loc)
    free = {str(s) for s in fwd_sym.free_symbols}
    if Y_CANON not in free:
        raise ValueError("transform must depend on the target variable")
    unknown = free - set(features) - {Y_CANON}
    if unknown:
        raise ValueError(f"unknown symbols in transform: {sorted(unknown)}")

    inv_candidates = []
    if inverse_str:
        canon_inv = _normalize_z_symbol(inverse_str, features)
        inv_candidates.append(sp.sympify(canon_inv, locals=loc))
    else:
        if sp.count_ops(fwd_sym) > 30:
            raise ValueError(f"transform too complex for implicit inversion: {expr_str}")
        inv_candidates.extend(sp.solve(sp.Eq(z_sym, fwd_sym), y_sym))

    if not inv_candidates:
        raise ValueError(f"could not symbolically invert transform: {expr_str}")

    fwd_args = [y_sym] + [loc[f] for f in features]
    inv_args = [z_sym] + [loc[f] for f in features]
    fwd_fn = sp.lambdify(fwd_args, fwd_sym, modules=NP_MODULES)

    with np.errstate(all="ignore"):
        z_vals = np.broadcast_to(np.asarray(fwd_fn(y_fit, *[X_fit[f] for f in features]), dtype=float), (len(y_fit),))
    if not np.isfinite(z_vals).all() or float(np.std(z_vals)) == 0.0:
        raise ValueError(f"transform not finite or constant on fit data: {expr_str}")

    chosen_inv = None
    chosen_inv_fn = None
    scale = max(float(np.max(np.abs(y_fit))), 1.0)
    for cand in inv_candidates:
        if any(str(s) not in set(features) | {Z_CANON} for s in cand.free_symbols):
            continue
        try:
            fn = sp.lambdify(inv_args, cand, modules=NP_MODULES)
            with np.errstate(all="ignore"):
                y_rec = np.broadcast_to(np.asarray(fn(z_vals, *[X_fit[f] for f in features]), dtype=float), (len(y_fit),))
            if not np.isfinite(y_rec).all():
                continue
            abs_y = np.abs(y_fit)
            abs_err = np.abs(y_rec - y_fit)
            rel_err = np.divide(abs_err, abs_y, out=abs_err.copy(), where=abs_y > 0.0)
            same_sign = np.all((y_fit == 0.0) | (np.sign(y_rec) == np.sign(y_fit)))
            if same_sign and float(np.max(rel_err)) < 1e-6 and float(np.max(np.abs(y_rec - y_fit))) / scale < 1e-8:
                chosen_inv = cand
                chosen_inv_fn = fn
                break
        except Exception:
            continue

    if chosen_inv is None:
        raise ValueError(f"transform inverse failed numerical round-trip on fit data: {expr_str}")

    dy_fn = sp.lambdify(fwd_args, sp.diff(fwd_sym, y_sym), modules=NP_MODULES)
    dx_fns = {}
    for f in features:
        if f in free:
            dx_fns[f] = sp.lambdify(fwd_args, sp.diff(fwd_sym, loc[f]), modules=NP_MODULES)

    return TargetTransform(
        name=name or expr_str.strip(),
        expr_str=to_engine(fwd_sym),
        inv_str=to_engine(chosen_inv),
        features=features,
        is_identity=False,
        _fwd_fn=fwd_fn,
        _inv_fn=chosen_inv_fn,
        _dy_fn=dy_fn,
        _dx_fns=dx_fns,
        _inv_sym=chosen_inv,
        _locals=loc,
    )


def prior_transforms(features, X_fit: dict, y_fit: np.ndarray, target_name: str = "y") -> list:
    """Domain-safe a priori reversible transforms (zero LLM cost).

    Strictly checks sign constancy on fit data for log|y| and 1/y^2 so inverse branches are exact.
    """
    out = [identity_transform(features)]
    ymin, ymax = float(np.min(y_fit)), float(np.max(y_fit))
    abs_min = float(np.min(np.abs(y_fit)))

    specs = []
    if ymin > 0.0:
        specs.append(("log_y", f"log({Y_CANON})", f"exp({Z_CANON})"))
        specs.append(("inv_sq_y", f"1/({Y_CANON}**2)", f"1/sqrt({Z_CANON})"))
    elif ymax < 0.0:
        specs.append(("log_neg_y", f"log(-({Y_CANON}))", f"-exp({Z_CANON})"))
        specs.append(("inv_sq_neg_y", f"1/({Y_CANON}**2)", f"-1/sqrt({Z_CANON})"))
    if abs_min > 0.0:
        specs.append(("inv_y", f"1/({Y_CANON})", f"1/({Z_CANON})"))

    for name, fwd, inv in specs:
        try:
            out.append(make_transform(fwd, features, X_fit, y_fit, target_name=Y_CANON, inverse_str=inv, name=name))
        except Exception:
            continue
    return out
