"""Unified per-row error bounds, composable storage+noise specification, double-double
arithmetic, and outward-rounded interval arithmetic for SR-Cert.

Storage models (unit roundoffs):
  u_in     inputs rounded after the target was computed (LLM-SRBench: float32; SRSD: 0)
  u_out    target rounded for storage (LLM-SRBench: float32; SRSD: 0)
  u_w      working precision of the generator (float64)
  tiny_out subnormal output floor (2^-149 for float32, 0 for float64)

Running error analysis (`bound`) propagates input rounding and per-operation float64
rounding through an expression tree. `ErrorSpec` composes a storage model with optional
bounded/high-probability measurement noise (relative or additive) so search, transform
propagation, certification, falsification, and SRSD share one exact tolerance model.
"""
from dataclasses import dataclass
import itertools
import math
from functools import lru_cache
import numpy as np
from scipy.special import ndtri
import sympy as sp

U32 = 2.0 ** -24
U64 = 2.0 ** -53
TINY = 2.0 ** -1074
TINY32 = 2.0 ** -149
SUBNORMAL32_HALF = 0.5 * TINY32

MODELS = {
    "float32-cast": dict(u_in=U32, u_out=U32, u_w=U64, tiny_out=TINY32),
    "float64": dict(u_in=0.0, u_out=0.0, u_w=U64, tiny_out=0.0),
}

EXACT = {"Abs", "sign"}
RANGE = {"sin": 2.0, "cos": 2.0, "tanh": 2.0, "atan": np.pi, "sign": 2.0}


@lru_cache(maxsize=2048)
def _compiled_partials(expr_str: str, used_vars: tuple):
    """Compile all symbolic partials for one expression once.

    ``tau`` is called for the same fixed expressions on several search and
    certification panels.  Keeping the cache key to the expression text and
    ordered variable names avoids rebuilding the SymPy derivative tree and
    NumPy lambdified functions for each panel.
    """
    from .vocab import NP_MODULES
    locals_ = {name: sp.Symbol(name, real=True) for name in used_vars}
    expr = sp.sympify(expr_str, locals=locals_)
    args = [locals_[name] for name in used_vars]
    return tuple(
        (name, sp.lambdify(args, sp.diff(expr, locals_[name]), modules=NP_MODULES),
         interval_fn(args, sp.diff(expr, locals_[name])))
        for name in used_vars
    )


def interval_fn(args, e):
    """Compile an expression for interval evaluation; unsupported nodes stay unresolved."""
    try:
        return sp.lambdify(args, e, modules=IV_MODULES)
    except Exception:
        return None


def box_deviation(ivfn, point, X, dx, names):
    """Enclose max |g(z)-point| on the input box; NaN denotes an unavailable bound."""
    point = np.asarray(point, dtype=float)
    if ivfn is None:
        return np.full_like(point, np.nan)
    box = []
    for k in names:
        x, d = np.asarray(X[k], float), np.asarray(dx[k], float)
        box.append(Interval(np.where(d == 0, x, _down(x-d)),
                            np.where(d == 0, x, _up(x+d))))
    try:
        with np.errstate(all="ignore"):
            out = Interval._wrap(ivfn(*box))
            lo, hi = np.broadcast_to(out.lo, point.shape), np.broadcast_to(out.hi, point.shape)
            dev = _up(np.maximum(hi-point, point-lo))
        return np.where(np.isfinite(lo) & np.isfinite(hi), np.maximum(dev, 0.0), np.nan)
    except Exception:
        return np.full_like(point, np.nan)


def input_envelope(e, X, u_in, dx_abs=0.0):
    """Signed first-order columns and a remainder enclosing input-box variation.

    Smooth terms retain cancellation between their Jacobian columns. Non-smooth
    terms and unavailable derivative enclosures use the whole-expression interval.
    Failure of both enclosures is unresolved, never a zero remainder.
    """
    n = len(next(iter(X.values())))
    names = tuple(k for k in X if any(str(s) == k for s in e.free_symbols))
    zeros = np.zeros(n)
    D = {k: zeros.copy() for k in X}
    if not names or (u_in == 0.0 and dx_abs == 0.0):
        return D, zeros
    dx = {k: u_in*np.abs(np.asarray(X[k], float)) + dx_abs for k in names}
    nonsmooth = e.has(sp.Abs, sp.sign, sp.Piecewise, sp.floor, sp.ceiling,
                     sp.Heaviside, sp.Min, sp.Max)
    remainder = zeros.copy()
    if not nonsmooth and sp.count_ops(e) <= 180:
        try:
            for name, fn, ivfn in _compiled_partials(sp.sstr(e, full_prec=True), names):
                with np.errstate(all="ignore"):
                    g = np.broadcast_to(np.asarray(fn(*[X[k] for k in names]), float), (n,))
                    osc = box_deviation(ivfn, g, X, dx, names)
                    D[name] = dx[name]*g
                    remainder = _up(remainder + dx[name]*osc)
            if np.isfinite(remainder).all() and all(np.isfinite(v).all() for v in D.values()):
                return D, remainder
        except Exception:
            pass
    from .vocab import NP_MODULES
    loc = {k: sp.Symbol(k, real=True) for k in names}
    args = [loc[k] for k in names]
    try:
        fn = sp.lambdify(args, e, modules=NP_MODULES)
        with np.errstate(all="ignore"):
            point = np.broadcast_to(np.asarray(fn(*[X[k] for k in names]), float), (n,))
        remainder = box_deviation(interval_fn(args, e), point, X, dx, names)
    except Exception:
        remainder = np.full(n, np.nan)
    return {k: zeros.copy() for k in X}, remainder


def storage_model(X, y):
    """'float32-cast' when every input and target are exactly float32-representable, else 'float64'."""
    cols = list(X.values()) + [y]
    return "float32-cast" if all(np.array_equal(np.asarray(c, np.float32).astype(float), c) for c in cols) else "float64"


def float32_half_ulp(arr: np.ndarray) -> np.ndarray:
    """Exact half-ULP of IEEE-754 float32 representation for each entry of `arr`."""
    a32 = np.asarray(arr, dtype=np.float32)
    nxt = np.nextafter(np.abs(a32), np.float32(np.inf))
    ulp = np.abs(nxt.astype(np.float64) - np.abs(a32).astype(np.float64))
    return np.maximum(0.5 * ulp, SUBNORMAL32_HALF)


def union_z(n: int, alpha: float = 0.01) -> float:
    """Two-sided Bonferroni Gaussian quantile z_{1 - alpha/(2n)}."""
    p = 1.0 - float(alpha) / (2.0 * max(int(n), 1))
    return float(ndtri(min(max(p, 0.5), 1.0 - 1e-15)))


@dataclass(frozen=True)
class ErrorSpec:
    """Single source of truth for storage precision + optional measurement noise."""
    storage: str = "float32-cast"
    u_in: float = U32
    u_out: float = U32
    u_w: float = U64
    tiny_out: float = TINY32
    noise_rel: float = 0.0
    noise_abs: float = 0.0
    noise_x_rel: float = 0.0
    noise_x_abs: float = 0.0
    noise_kind: str = "none"

    @classmethod
    def from_storage(
        cls,
        storage: str,
        *,
        noise_rel: float = 0.0,
        noise_abs: float = 0.0,
        noise_x_rel: float = 0.0,
        noise_x_abs: float = 0.0,
        noise_kind: str = "none",
    ) -> "ErrorSpec":
        m = MODELS[storage]
        return cls(
            storage=storage,
            u_in=m["u_in"],
            u_out=m["u_out"],
            u_w=m["u_w"],
            tiny_out=m["tiny_out"],
            noise_rel=float(noise_rel),
            noise_abs=float(noise_abs),
            noise_x_rel=float(noise_x_rel),
            noise_x_abs=float(noise_x_abs),
            noise_kind=noise_kind,
        )

    @classmethod
    def from_task(cls, task, rows=None) -> "ErrorSpec":
        """Use explicit storage metadata or infer it from only the selected rows."""
        meta = task.meta
        st = meta.get("storage")
        if st is None:
            X, y = (task.X, task.y) if rows is None else ({k: v[rows] for k, v in task.X.items()}, task.y[rows])
            st = storage_model(X, y)
        return cls.from_storage(
            st,
            noise_rel=meta.get("noise_bound", 0.0),
            noise_abs=meta.get("noise_abs", 0.0),
            noise_x_rel=meta.get("noise_x_rel", 0.0),
            noise_x_abs=meta.get("noise_x_abs", 0.0),
            noise_kind=meta.get("noise_kind", "none"),
        )

    @classmethod
    def with_relative_noise(cls, storage: str, level: float, n: int, kind: str = "uniform", alpha: float = 0.01) -> "ErrorSpec":
        """Compose storage model with relative target noise y = y0 * (1 + eps).

        Since |y0| <= |y| / (1 - z*level), total output error (pre-noise storage + relative noise) is
        bounded by ((u_out + z*level) / (1 - z*level)) * |y| + tiny_out.
        """
        z = 1.0 if kind == "uniform" else union_z(n, alpha)
        if z * level >= 1.0:
            raise ValueError(f"relative noise bound z*level={z * level:.4g} >= 1 cannot be inverted to observed |y|")
        u_out = MODELS[storage]["u_out"]
        extra_rel = (z * level * (1.0 + u_out)) / (1.0 - z * level)
        return cls.from_storage(storage, noise_rel=extra_rel, noise_kind=kind)

    @classmethod
    def with_additive_noise(cls, storage: str, sigma_y: float, n: int, kind: str = "uniform", alpha: float = 1e-3,
                            sigma_x: float = 0.0, n_inputs: int = 0) -> "ErrorSpec":
        """Compose storage model with additive measurement noise |y - y0| <= z*sigma_y, |x - x0| <= z*sigma_x.

        When input noise is also present (sigma_x > 0), the Bonferroni event count covers both y and
        all noisy input coordinates: n * (1 + max(n_inputs, 1)).
        """
        n_events = n * (1 + max(int(n_inputs), 1)) if sigma_x > 0.0 else n
        z = 1.0 if kind == "uniform" else union_z(n_events, alpha)
        return cls.from_storage(storage, noise_abs=z * sigma_y, noise_x_abs=z * sigma_x, noise_kind=kind)

    @property
    def eff_u_in(self) -> float:
        return self.u_in + self.noise_x_rel

    @property
    def x_abs(self) -> float:
        """Absolute input uncertainty used by whole-model propagation."""
        return self.noise_x_abs

    @property
    def eff_u_out(self) -> float:
        return self.u_out + self.noise_rel

    def base_tau(self, y: np.ndarray) -> np.ndarray:
        """Target storage + noise tolerance before input/evaluation terms."""
        return self.eff_u_out * np.abs(y) + self.noise_abs + self.tiny_out

    def delta_x(self, X: dict, exact_ulp: bool = False) -> dict:
        """Per-point input error half-widths {feature: np.ndarray}."""
        out = {}
        for k, v in X.items():
            a = np.asarray(v, dtype=float)
            if exact_ulp and self.storage == "float32-cast":
                st_dx = np.where(a == 0.0, 0.0, float32_half_ulp(a))
            else:
                st_dx = self.u_in * np.abs(a)
            out[k] = st_dx + self.noise_x_rel * np.abs(a) + self.noise_x_abs
        return out

    def delta_y(self, y: np.ndarray, exact_ulp: bool = False) -> np.ndarray:
        """Per-point output error half-widths."""
        a = np.asarray(y, dtype=float)
        if exact_ulp and self.storage == "float32-cast":
            st_dy = float32_half_ulp(a)
        else:
            st_dy = self.u_out * np.abs(a) + self.tiny_out
        return st_dy + self.noise_rel * np.abs(a) + self.noise_abs


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _split(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    """Split a binary64 product using bounded mantissas before rescaling."""
    p = a * b
    am, ae = np.frexp(a)
    bm, be = np.frexp(b)
    exponent = ae + be
    pm = am * bm
    ah, al = _split(am)
    bh, bl = _split(bm)
    em = ((ah * bh - pm) + ah * bl + al * bh) + al * bl

    rounded_mantissa = np.ldexp(p, -exponent)
    return p, np.ldexp((pm - rounded_mantissa) + em, exponent)


def resid(A: np.ndarray, c: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute A c - y in double-double precision (~u64^2 relative to largest summand)."""
    s, comp = -y.copy(), np.zeros_like(y)
    for j in range(A.shape[1]):
        p, e1 = two_prod(A[:, j], c[j])
        s, e2 = two_sum(s, p)
        comp += e1 + e2
    return s + comp


def dd_dot_bounds(a: np.ndarray, b: np.ndarray) -> tuple:
    """Compute (lo, hi) rigorous float64 enclosure of exact inner product sum_i a_i * b_i.

    Uses exact Error-Free Transformation (TwoProd) followed by C-level exact Shewchuk
    summation (`math.fsum`), padded with a conservative rounding/underflow margin.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    with np.errstate(all="ignore"):
        p, e1 = two_prod(a, b)
    if not (np.isfinite(p).all() and np.isfinite(e1).all()):
        return -float("inf"), float("inf")
    try:
        val = math.fsum(itertools.chain(p.tolist(), e1.tolist()))
    except OverflowError:
        return -float("inf"), float("inf")
    if not math.isfinite(val):
        return -float("inf"), float("inf")

    margin = 2.0 * U64 * abs(val) + (2 * n + 4) * TINY
    lo = float(np.nextafter(val - margin, -np.inf))
    hi = float(np.nextafter(val + margin, np.inf))
    return lo, hi


def _rnd(v, u_w, ulps=1.0):
    return ulps * u_w * np.abs(v) + TINY


def _uncertain_value(value, error):
    return Interval(np.where(error == 0, value, _down(value-error)),
                    np.where(error == 0, value, _up(value+error)))


def _enclosure_error(value, enclosure):
    return _up(np.maximum(np.abs(enclosure.lo-value), np.abs(enclosure.hi-value)))


def _unary(name, a):
    """(value, |derivative|) of a unary function at a."""
    with np.errstate(all="ignore"):
        if name == "sin":
            return np.sin(a), np.abs(np.cos(a))
        if name == "cos":
            return np.cos(a), np.abs(np.sin(a))
        if name == "tan":
            v = np.tan(a)
            return v, 1.0 + v * v
        if name == "exp":
            v = np.exp(a)
            return v, np.abs(v)
        if name == "log":
            return np.log(a), 1.0 / np.abs(a)
        if name == "sinh":
            return np.sinh(a), np.abs(np.cosh(a))
        if name == "cosh":
            return np.cosh(a), np.abs(np.sinh(a))
        if name == "tanh":
            v = np.tanh(a)
            return v, 1.0 - v * v
        if name == "atan":
            return np.arctan(a), 1.0 / (1.0 + a * a)
        if name == "asin":
            return np.arcsin(a), 1.0 / np.sqrt(np.abs(1.0 - a * a))
        if name == "acos":
            return np.arccos(a), 1.0 / np.sqrt(np.abs(1.0 - a * a))
        if name == "asinh":
            return np.arcsinh(a), 1.0 / np.sqrt(1.0 + a * a)
        if name == "acosh":
            return np.arccosh(a), 1.0 / np.sqrt(np.maximum(a * a - 1.0, 0.0))
        if name == "atanh":
            return np.arctanh(a), 1.0 / np.abs(1.0 - a * a)
        if name == "csc":
            s = np.sin(a)
            return 1.0 / s, np.abs(np.cos(a)) / (s * s)
        if name == "sec":
            c = np.cos(a)
            return 1.0 / c, np.abs(np.sin(a)) / (c * c)
        if name == "cot":
            s = np.sin(a)
            return np.cos(a) / s, 1.0 / (s * s)
        if name == "Abs":
            return np.abs(a), np.ones_like(a)
        if name == "sign":
            return np.sign(a), np.zeros_like(a)
    raise ValueError(f"unsupported function {name}")


def bound(e, X, u_in, u_w, dx_abs: float = 0.0, x_abs: float = None):
    """(value, error bound) of SymPy expression `e` evaluated on dict `X` (name -> array)."""
    if x_abs is not None:
        dx_abs = float(x_abs)
    n = len(next(iter(X.values())))
    if e.is_Symbol:
        v = np.asarray(X[str(e)], float)
        return v, u_in * np.abs(v) + dx_abs
    if e.is_Number or e in (sp.pi, sp.E):
        v = float(e)
        exact = e.is_Integer
        return np.full(n, v), np.full(n, 0.0 if exact else u_w * abs(v))
    args = [bound(a, X, u_in, u_w, dx_abs=dx_abs) for a in e.args]
    with np.errstate(all="ignore"):
        if e.is_Add:
            v = sum(a for a, _ in args)
            err = sum(d for _, d in args) + (len(args) - 1) * u_w * sum(np.abs(a) for a, _ in args) + TINY
            return v, err
        if e.is_Mul:
            v, err = args[0]
            for a, da in args[1:]:
                product = v*a
                err = _up(np.abs(v)*da + np.abs(a)*err + err*da + _rnd(product, u_w))
                v = product
            return v, err
        if e.is_Pow:
            (a, da), (b, db) = args
            v = np.power(a, b)
            base_iv = _uncertain_value(a, da)
            if e.args[0].is_nonnegative:
                base_iv.lo = np.maximum(base_iv.lo, 0.0)
            ex = e.args[1]
            if ex.is_Number:
                p = float(ex)
                ulps = max(1.0, abs(p) - 1) if ex.is_Integer else 2.0
                enclosure = base_iv ** p
                return v, _up(_enclosure_error(v, enclosure) + _rnd(v, u_w, ulps))
            enclosure = base_iv ** _uncertain_value(b, db)
            return v, _up(_enclosure_error(v, enclosure) + _rnd(v, u_w, 2))
        if len(args) == 1:
            (a, da), = args
            name = type(e).__name__
            v, _ = _unary(name, a)
            enclosure = IV_MODULES[0][name](_uncertain_value(a, da))
            err = _enclosure_error(v, enclosure) + (0.0 if name in EXACT else _rnd(v, u_w, 2))
            if name in RANGE:
                err = np.minimum(err, RANGE[name])
            return v, err
    raise ValueError(f"unsupported node {e.func}")


def propagated_error(e, X, spec):
    """Expression value and input/evaluation error, excluding target noise/storage."""


    v, err_w = bound(e, X, 0.0, spec.u_w, x_abs=0.0)
    v = np.broadcast_to(np.asarray(v, float), (len(next(iter(X.values()))),))
    err_w = np.broadcast_to(np.asarray(err_w, float), v.shape)
    D, remainder = input_envelope(e, X, spec.eff_u_in, spec.x_abs)
    err_in = sum(np.abs(d) for d in D.values()) + remainder
    return v, _up(err_w + err_in)


def tau(e, X, model, y=None):
    """Value and input/evaluation plus observed-target tolerance for an expression."""
    spec = model if isinstance(model, ErrorSpec) else ErrorSpec.from_storage(model)
    v, error = propagated_error(e, X, spec)
    out_tol = spec.base_tau(y if y is not None else v)
    return v, _up(error + out_tol)


def _down(x):
    a = np.asarray(x, dtype=float)
    return np.where(np.isfinite(a), np.nextafter(a, -np.inf), a)


def _up(x):
    a = np.asarray(x, dtype=float)
    return np.where(np.isfinite(a), np.nextafter(a, np.inf), a)


class Interval:
    """Outward-rounded vectorized real interval [lo, hi] for exact enclosures."""

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = self.lo.copy() if hi is None else np.asarray(hi, dtype=float)

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Interval) else Interval(x, x)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        o = self._wrap(other)
        return Interval(_down(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __sub__(self, other):
        o = self._wrap(other)
        return Interval(_down(self.lo - o.hi), _up(self.hi - o.lo))

    def __rsub__(self, other):
        o = self._wrap(other)
        return Interval(_down(o.lo - self.hi), _up(o.hi - self.lo))

    def __mul__(self, other):
        o = self._wrap(other)
        p1, p2, p3, p4 = self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi
        lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
        hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
        return Interval(_down(lo), _up(hi))

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._wrap(other)
        contains_zero = (o.lo <= 0.0) & (o.hi >= 0.0)
        both_inf = np.isinf(o.lo) & np.isinf(o.hi) & (np.sign(o.lo) == np.sign(o.hi))
        with np.errstate(all="ignore"):
            inv_lo = np.where(both_inf, np.nan, np.where(contains_zero, -np.inf, _down(1.0 / o.hi)))
            inv_hi = np.where(both_inf, np.nan, np.where(contains_zero, np.inf, _up(1.0 / o.lo)))
        return self * Interval(inv_lo, inv_hi)

    def __rtruediv__(self, other):
        return self._wrap(other) / self

    def __rpow__(self, other):
        return self._wrap(other) ** self

    def __pow__(self, other):
        if isinstance(other, (int, float, np.number)):
            p = float(other)
            if p == int(p):
                n = int(p)
                if n == 0:
                    return Interval(np.ones_like(self.lo), np.ones_like(self.hi))
                if n > 0:
                    a, b = self.lo ** n, self.hi ** n
                    if n % 2 == 0:
                        crosses = (self.lo <= 0.0) & (self.hi >= 0.0)
                        lo = np.where(crosses, 0.0, _down(np.minimum(a, b)))
                        hi = _up(np.maximum(a, b))
                        return Interval(lo, hi)
                    return Interval(_down(np.minimum(a, b)), _up(np.maximum(a, b)))
                return Interval(1.0, 1.0) / (self ** (-n))

            p_lo, p_hi = float(np.nextafter(p, -np.inf)), float(np.nextafter(p, np.inf))
            with np.errstate(all="ignore"):
                vals = [
                    np.where(self.lo >= 0.0, self.lo ** p_lo, np.nan),
                    np.where(self.lo >= 0.0, self.lo ** p_hi, np.nan),
                    np.where(self.hi >= 0.0, self.hi ** p_lo, np.nan),
                    np.where(self.hi >= 0.0, self.hi ** p_hi, np.nan),
                ]
                lo = np.minimum(np.minimum(vals[0], vals[1]), np.minimum(vals[2], vals[3]))
                hi = np.maximum(np.maximum(vals[0], vals[1]), np.maximum(vals[2], vals[3]))
            return Interval(np.where((self.lo == 0.0) & (p > 0), 0.0, _down(lo)), _up(hi))
        o = self._wrap(other)
        return iv_exp(o * iv_log(self))


def iv_abs(x):
    iv = Interval._wrap(x)
    crosses = (iv.lo <= 0.0) & (iv.hi >= 0.0)
    lo = np.where(crosses, 0.0, np.minimum(np.abs(iv.lo), np.abs(iv.hi)))
    hi = np.maximum(np.abs(iv.lo), np.abs(iv.hi))
    return Interval(lo, hi)


def iv_exp(x):
    iv = Interval._wrap(x)
    with np.errstate(all="ignore"):
        return Interval(_down(np.exp(iv.lo)), _up(np.exp(iv.hi)))


def iv_log(x):
    iv = Interval._wrap(x)
    with np.errstate(all="ignore"):
        return Interval(
            np.where(iv.lo > 0.0, _down(np.log(iv.lo)), np.nan),
            np.where(iv.hi > 0.0, _up(np.log(iv.hi)), np.nan),
        )


def iv_sqrt(x):
    iv = Interval._wrap(x)
    with np.errstate(all="ignore"):
        return Interval(
            np.where(iv.lo >= 0.0, np.where(iv.lo == 0.0, 0.0, _down(np.sqrt(iv.lo))), np.nan),
            np.where(iv.hi >= 0.0, _up(np.sqrt(iv.hi)), np.nan),
        )


def iv_sin(x):
    iv = Interval._wrap(x)
    wide = (iv.hi - iv.lo) >= 2.0 * np.pi
    s1, s2 = np.sin(iv.lo), np.sin(iv.hi)
    lo = _down(np.minimum(s1, s2))
    hi = _up(np.maximum(s1, s2))
    k_max = np.ceil((iv.lo - 0.5 * np.pi) / (2.0 * np.pi))
    has_max = (0.5 * np.pi + 2.0 * np.pi * k_max) <= iv.hi
    k_min = np.ceil((iv.lo + 0.5 * np.pi) / (2.0 * np.pi))
    has_min = (-0.5 * np.pi + 2.0 * np.pi * k_min) <= iv.hi
    hi = np.minimum(1.0, np.where(wide | has_max, 1.0, hi))
    lo = np.maximum(-1.0, np.where(wide | has_min, -1.0, lo))
    return Interval(lo, hi)


def iv_cos(x):
    iv = Interval._wrap(x)
    return iv_sin(iv + 0.5 * np.pi)


def iv_tanh(x):
    iv = Interval._wrap(x)
    return Interval(np.maximum(-1.0, _down(np.tanh(iv.lo))), np.minimum(1.0, _up(np.tanh(iv.hi))))


def iv_atan(x):
    iv = Interval._wrap(x)
    return Interval(_down(np.arctan(iv.lo)), _up(np.arctan(iv.hi)))


def iv_tan(x):
    iv = Interval._wrap(x)
    pole = np.ceil((iv.lo - np.pi/2)/np.pi)*np.pi + np.pi/2
    crosses = pole <= iv.hi
    with np.errstate(all="ignore"):
        return Interval(np.where(crosses, -np.inf, _down(np.tan(iv.lo))),
                        np.where(crosses, np.inf, _up(np.tan(iv.hi))))


def iv_monotone(x, fn, lower=-np.inf, upper=np.inf, decreasing=False, closed=False):
    iv = Interval._wrap(x)
    valid = ((iv.lo >= lower) & (iv.hi <= upper) if closed else
             (iv.lo > lower) & (iv.hi < upper))
    with np.errstate(all="ignore"):
        a, b = (fn(iv.hi), fn(iv.lo)) if decreasing else (fn(iv.lo), fn(iv.hi))
    return Interval(np.where(valid, _down(a), np.nan), np.where(valid, _up(b), np.nan))


def iv_sign(x):
    iv = Interval._wrap(x)
    return Interval(np.sign(iv.lo), np.sign(iv.hi))


IV_MODULES = [
    {
        "abs": iv_abs,
        "Abs": iv_abs,
        "exp": iv_exp,
        "log": iv_log,
        "sqrt": iv_sqrt,
        "sin": iv_sin,
        "cos": iv_cos,
        "tanh": iv_tanh,
        "atan": iv_atan,
        "tan": iv_tan,
        "asin": lambda x: iv_monotone(x, np.arcsin, -1.0, 1.0, closed=True),
        "acos": lambda x: iv_monotone(x, np.arccos, -1.0, 1.0, decreasing=True, closed=True),
        "atanh": lambda x: iv_monotone(x, np.arctanh, -1.0, 1.0),
        "csc": lambda x: 1.0 / iv_sin(x),
        "sec": lambda x: 1.0 / iv_cos(x),
        "cot": lambda x: iv_cos(x) / iv_sin(x),
        "sign": iv_sign,
        "sinh": lambda x: Interval(_down(np.sinh(Interval._wrap(x).lo)), _up(np.sinh(Interval._wrap(x).hi))),
        "cosh": lambda x: Interval(
            np.where(
                (Interval._wrap(x).lo <= 0.0) & (Interval._wrap(x).hi >= 0.0),
                1.0,
                _down(np.minimum(np.cosh(Interval._wrap(x).lo), np.cosh(Interval._wrap(x).hi))),
            ),
            _up(np.maximum(np.cosh(Interval._wrap(x).lo), np.cosh(Interval._wrap(x).hi))),
        ),
        "acosh": lambda x: Interval(_down(np.arccosh(Interval._wrap(x).lo)), _up(np.arccosh(Interval._wrap(x).hi))),
        "asinh": lambda x: Interval(_down(np.arcsinh(Interval._wrap(x).lo)), _up(np.arcsinh(Interval._wrap(x).hi))),
    },
    "numpy",
]


def interval_consistent_expr(expr_str: str, features, X: dict, y: np.ndarray, spec: ErrorSpec) -> dict:
    """Outward-rounded enclosure check: f(B_i) intersects Y_i^eval for every row.

    Disjointness (violations > 0) rigorously falsifies the formula without any smoothness
    assumption; overlap (violations == 0) is a necessary condition for exact consistency.
    """
    from .vocab import parse_sympy

    try:
        e, loc = parse_sympy(expr_str, features, evaluate=False)
        used = [f for f in features if f in {str(s) for s in e.free_symbols}]
        fn = sp.lambdify([loc[f] for f in used], e, modules=IV_MODULES)
        dx = spec.delta_x(X, exact_ulp=True)

        _, ew = bound(e, X, 0.0, spec.u_w)
        if not np.isfinite(ew).all():
            return {"checked": False, "consistent": None, "violations": None}
        dy = spec.delta_y(y, exact_ulp=True) + ew
        iv_args = []
        for f in used:
            xf = np.asarray(X[f], dtype=float)
            dxf = dx[f]

            lo = np.where((xf == 0.0) & (spec.noise_x_abs == 0.0), 0.0, _down(xf - dxf))
            hi = np.where((xf == 0.0) & (spec.noise_x_abs == 0.0), 0.0, _up(xf + dxf))
            iv_args.append(Interval(lo, hi))
        with np.errstate(all="ignore"):
            out = Interval._wrap(fn(*iv_args))
        lo = np.broadcast_to(out.lo, (len(y),))
        hi = np.broadcast_to(out.hi, (len(y),))
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            return {"checked": False, "consistent": None, "violations": None}
        y_lo, y_hi = _down(y - dy), _up(y + dy)
        ok = (lo <= y_hi) & (hi >= y_lo)
        return {"checked": True, "consistent": bool(ok.all()), "violations": int((~ok).sum())}
    except Exception:
        return {"checked": False, "consistent": None, "violations": None}
