"""Term vocabulary: fixed base tables, parametric templates, analytical gradients, and AST complexity.

A term is an expression string in mathematical syntax. Linear coefficients are never part of a term;
the solver adds one per term. A template may contain up to two nonlinear parameters (k1, k2), which are
first scanned on a grid and then refined.
"""
from dataclasses import dataclass, field
import itertools
import re
import numpy as np
import sympy as sp

FUNCS = {
    "exp": sp.exp,
    "log": sp.log,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "tanh": sp.tanh,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "atan": sp.atan,
    "asin": sp.asin,
    "acos": sp.acos,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "arccosh": sp.acosh,
    "arcsinh": sp.asinh,
    "atanh": sp.atanh,
    "arctanh": sp.atanh,
    "sign": sp.sign,
    "csc": sp.csc,
    "sec": sp.sec,
    "cot": sp.cot,
    "pi": sp.pi,
}

NP_MODULES = [
    {
        "sign": np.sign,
        "abs": np.abs,
        "Abs": np.abs,
        "atan": np.arctan,
        "asin": np.arcsin,
        "acos": np.arccos,
        "asinh": np.arcsinh,
        "acosh": np.arccosh,
        "atanh": np.arctanh,
        "csc": lambda x: 1.0 / np.sin(x),
        "sec": lambda x: 1.0 / np.cos(x),
        "cot": lambda x: 1.0 / np.tan(x),
        "Heaviside": lambda x, h0=0.5: np.heaviside(x, h0),
        "DiracDelta": lambda *a: np.zeros_like(np.asarray(a[0], float)),
    },
    "numpy",
]

MAX_PARAMS = 2


def to_engine(e) -> str:
    s = sp.sstr(e, full_prec=True)
    return s.replace("Abs(", "abs(")


def _symbols(features, params=()):
    loc = dict(FUNCS)
    loc.update({n: sp.Symbol(n, real=True) for n in list(features) + list(params)})
    return loc


_HUGE_EXP_RE = re.compile(r"[eE][+-]?(\d+)")


def parse_sympy(expr: str, features, params=(), evaluate: bool = True):
    s = str(expr).replace("^", "**")
    for m in _HUGE_EXP_RE.finditer(s):
        if int(m.group(1)) > 350:
            raise ValueError(f"literal exponent {m.group(0)} outside float64 range")
    loc = _symbols(features, params)
    return sp.sympify(s, locals=loc, evaluate=evaluate), loc


def ast_complexity(expr_str: str, features=()) -> int:
    """Expression tree complexity: operator count + free symbols + numeric atoms."""
    try:
        e, _ = parse_sympy(expr_str, features)
        ops = int(sp.count_ops(e))
        atoms = len(e.atoms(sp.Symbol, sp.Number))
        return max(1, ops + atoms)
    except Exception:
        return 999


def _clean_derivative(de):
    """Replace unevaluated Abs/sign derivatives with real subgradients; None if still symbolic Derivative."""
    for d in list(de.atoms(sp.Derivative)):
        if isinstance(d.expr, sp.Abs) and len(d.variables) == 1:
            arg = d.expr.args[0]
            if d.variables[0] == arg:
                de = de.subs(d, sp.sign(arg))
        elif isinstance(d.expr, sp.sign) and len(d.variables) == 1:
            de = de.subs(d, sp.Integer(0))
    if de.has(sp.Derivative):
        return None
    return de


@dataclass
class Term:
    expr: str
    params: tuple = ()
    lower: tuple = ()
    upper: tuple = ()
    grid: list = field(default_factory=list)
    source: str = "base"
    fn: object = None
    grad_fns: dict = field(default_factory=dict)
    variables: list = field(default_factory=list)
    complexity: int = 1
    _locals: dict = field(default_factory=dict, repr=False)
    _sym: object = field(default=None, repr=False)

    @property
    def key(self):
        return self.expr

    def value(self, X, p=()):
        n = len(next(iter(X.values())))
        with np.errstate(all="ignore"):
            out = self.fn(*[X[k] for k in self.variables], *p)
        return np.broadcast_to(np.asarray(out, float), (n,))

    def grad_value(self, X, feature: str, p=()):
        """Analytical partial derivative d(term)/d(feature), compiled lazily on first use."""
        n = len(next(iter(X.values())))
        if feature not in self.variables:
            return np.zeros(n, dtype=float)
        if feature not in self.grad_fns:
            try:
                e = self._sym if self._sym is not None else sp.sympify(self.expr, locals=self._locals)
                arg_syms = [self._locals[f] for f in self.variables] + [self._locals[pn] for pn in self.params]
                de = _clean_derivative(sp.diff(e, self._locals[feature]))
                self.grad_fns[feature] = sp.lambdify(arg_syms, de, modules=NP_MODULES) if de is not None else None
            except Exception:
                self.grad_fns[feature] = None
        gfn = self.grad_fns.get(feature)
        if gfn is not None:
            with np.errstate(all="ignore"):
                out = gfn(*[X[k] for k in self.variables], *p)
            arr = np.broadcast_to(np.asarray(out, float), (n,))
            if np.isfinite(arr).all():
                return arr
        xk = X[feature]
        h = np.where(np.abs(xk) > 0, 1e-6 * np.abs(xk), 1e-12)
        Xp, Xm = dict(X), dict(X)
        Xp[feature], Xm[feature] = xk + h, xk - h
        with np.errstate(all="ignore"):
            return (self.value(Xp, p) - self.value(Xm, p)) / (2.0 * h)

    def render(self, p=()):
        s = self._sym if self._sym is not None else sp.sympify(self.expr, locals=self._locals)
        if self.params:
            s = s.subs({sp.Symbol(n, real=True): float(v) for n, v in zip(self.params, p)})
        return to_engine(s)


def make_term(expr, features, params=(), lower=None, upper=None, source="base", grid_points=None) -> Term:
    params = tuple(params)
    if len(params) > MAX_PARAMS:
        raise ValueError(f"at most {MAX_PARAMS} parameters")
    e, loc = parse_sympy(expr, features, params)
    if not isinstance(e, sp.Expr) or e.has(sp.core.relational.Relational, sp.Piecewise, sp.Mod, sp.Min, sp.Max):
        raise ValueError(f"unsupported expression construct in term: {expr}")
    free = {str(s) for s in e.free_symbols}
    unknown = free - set(features) - set(params)
    if unknown:
        raise ValueError(f"unknown symbols {sorted(unknown)}")
    used = [f for f in features if f in free]
    if not used:
        raise ValueError("term uses no input")
    arg_syms = [loc[f] for f in used] + [loc[p] for p in params]
    fn = sp.lambdify(arg_syms, e, modules=NP_MODULES)
    lower = tuple(lower) if lower is not None else tuple(-np.inf for _ in params)
    upper = tuple(upper) if upper is not None else tuple(np.inf for _ in params)
    eng = to_engine(e)
    comp = max(1, int(sp.count_ops(e)) + len(e.atoms(sp.Symbol, sp.Number)))
    t = Term(
        expr=eng,
        params=params,
        lower=lower,
        upper=upper,
        source=source,
        fn=fn,
        grad_fns={},
        variables=used,
        complexity=comp,
        _locals=loc,
        _sym=e,
    )
    t.grid = default_grid(lower, upper, grid_points) if params else [()]
    return t


def axis(lo, hi, n):
    """Grid along one parameter: log-spaced magnitudes over the allowed sign(s)."""
    lo = -1e3 if not np.isfinite(lo) else float(lo)
    hi = 1e3 if not np.isfinite(hi) else float(hi)
    pts = []
    if hi > 0:
        a = max(lo, 0.0) if lo > 0 else 1e-3
        pts += list(np.geomspace(max(a, 1e-3), hi, n))
    if lo < 0:
        b = -min(hi, 0.0) if hi < 0 else 1e-3
        pts += list(-np.geomspace(max(b, 1e-3), -lo, n))
    return sorted(set(float(v) for v in pts))


def default_grid(lower, upper, n=None):
    if len(lower) == 1:
        return [(v,) for v in axis(lower[0], upper[0], n or 100)]
    a = axis(lower[0], upper[0], n or 20)
    b = axis(lower[1], upper[1], n or 20)
    return list(itertools.product(a, b))


GENERIC = ["{u}", "{u}**2", "{u}**3", "exp({u})", "sin({u})", "cos({u})"]
GENERIC_POS = ["sqrt({u})", "log({u})"]
GENERIC_NONZERO = ["1/{u}"]


def generic_table(features, X):
    """A priori operator set (PySR/SINDy-style defaults), independent of benchmark tasks."""
    terms = []
    for u in features:
        lo = float(np.min(X[u]))
        forms = list(GENERIC) + (GENERIC_POS if lo > 0 else []) + (GENERIC_NONZERO if np.min(np.abs(X[u])) > 0 else [])
        terms += [f.format(u=u) for f in forms]
    for a, b in itertools.combinations(features, 2):
        terms.append(f"{a}*{b}")
    out, seen = [], set()
    for e in terms:
        t = make_term(e, features)
        if t.expr not in seen:
            seen.add(t.expr)
            out.append(t)
    for u in features:
        s = float(np.std(X[u])) or 1.0
        scaled = [
            (f"sin(k1*{u})", 0.01 / s, 10.0 / s),
            (f"cos(k1*{u})", 0.01 / s, 10.0 / s),
            (f"exp(k1*{u})", -10.0 / s, 10.0 / s),
        ]
        if float(np.min(X[u])) > 0:
            scaled.append((f"{u}**k1", -3.0, 3.0))
        for expr, lo, hi in scaled:
            t = make_term(expr, features, ["k1"], [lo], [hi])
            if t.expr not in seen:
                seen.add(t.expr)
                out.append(t)
    return out


def table(kind, features, X):
    if kind == "generic":
        return generic_table(features, X)
    if kind == "none":
        return []
    raise ValueError(kind)
