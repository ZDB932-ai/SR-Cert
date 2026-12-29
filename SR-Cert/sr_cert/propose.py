"""Term and target-transform proposals with residual feedback."""
import ast
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import re
import numpy as np
import sympy as sp
from .llm import LLMResponseError
from .transform import make_transform
from .vocab import FUNCS, NP_MODULES, make_term, parse_sympy

SYSTEM = """You help a verification-first symbolic-regression solver discover the exact governing equation.
The solver combines additive terms, fits all linear coefficients via error-weighted optimization,
tunes up to two nonlinear parameters (k1, k2), and rigorously falsifies any candidate whose maximum
pointwise error exceeds the data precision tolerance (rho > 1).

You may propose:
1. "terms": new additive term templates missing from the vocabulary (no leading linear constant,
   no additive constant, at most two nonlinear parameters k1 and k2 with plausible ranges).
2. "transforms" (optional, at most 2): reversible algebraic target transformations z = T(y, x)
   that linearize multiplicative, reciprocal, or nested equations (for example, multiplying out a
   denominator like "y * <input_a>", or peeling known factors like "<input_a> * <input_b> / (<input_c> * y)").
   Always use the exact target symbol shown in the prompt (or "y") and the exact input names.

Allowed functions: exp, log, sin, cos, tan, tanh, sinh, cosh, atan, asin, acos, acosh, asinh,
sqrt, abs, sign; powers with **. Do not repeat templates or transforms already tried.

Answer with JSON only:
{
  "terms": [{"term": "z**2*tanh(k1*w)", "params": {"k1": [0.01, 10]}, "why": "short reason"}],
  "transforms": [{"expr": "y * w", "inverse": "z / w", "why": "peel denominator w"}]
}"""


@dataclass
class Proposal:
    terms: list = field(default_factory=list)
    transforms: list = field(default_factory=list)
    parse_errors: list = field(default_factory=list)
    raw_text: str = ""
    usage: dict = field(default_factory=dict)


class Proposer(ABC):
    @abstractmethod
    def propose(self, task, status, best_struct, vocab, tried_terms, tried_transforms, round_no: int,
                archive_dir=None, deadline=None) -> Proposal:
        """Return new candidate terms and optional reversible transforms."""


def _fmt(v: float) -> str:
    return f"{float(v):.4g}"


def _sign_split(u: np.ndarray, r: np.ndarray, s: float, bins: int) -> str:
    """Even/odd parts of the residual in an input that takes both signs, compared at equal |u|."""
    a = np.abs(u)
    q = np.quantile(a, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, a, side="right") - 1, 0, bins - 1)
    even, odd, e2, o2 = [], [], 0.0, 0.0
    for b in range(bins):
        pos, neg = (idx == b) & (u > 0), (idx == b) & (u < 0)
        if pos.sum() < 3 or neg.sum() < 3:
            even.append(float("nan")); odd.append(float("nan")); continue
        mp, mn = float(np.mean(r[pos])) / s, float(np.mean(r[neg])) / s
        even.append((mp + mn) / 2); odd.append((mp - mn) / 2)
        w = int(pos.sum() + neg.sum())
        e2 += w * even[-1] ** 2; o2 += w * odd[-1] ** 2
    if e2 + o2 == 0.0:
        return ""
    return (f"    sign split at equal magnitude (even part share {e2 / (e2 + o2):.2f}); "
            f"even: {', '.join(f'{m:+.2e}' for m in even)}; odd: {', '.join(f'{m:+.2e}' for m in odd)}")


def _residual_profile(task, formula_str: str, bins: int = 8, symmetry: bool = False) -> str:
    """Binned residual profile computed strictly on fit + val rows (never task.cert).

    For inputs taking both signs, `symmetry` adds the even/odd split of the residual at equal |u|.
    """
    if not formula_str:
        return ""
    rows = np.concatenate([task.fit, task.val])
    X = {k: v[rows] for k, v in task.X.items()}
    y = task.y[rows]
    try:
        e, loc = parse_sympy(formula_str, task.features)
        used = [f for f in task.features if f in {str(s) for s in e.free_symbols}]
        fn = sp.lambdify([loc[f] for f in used], e, modules=NP_MODULES)
        with np.errstate(all="ignore"):
            pred = np.broadcast_to(np.asarray(fn(*[X[f] for f in used]), dtype=float), (len(y),))
        r = y - pred
        if not np.isfinite(r).all():
            return ""
    except Exception:
        return ""
    s = float(np.std(y)) or 1.0
    lines = []
    for k, v in X.items():
        q = np.quantile(v, np.linspace(0, 1, bins + 1))
        idx = np.clip(np.searchsorted(q, v, side="right") - 1, 0, bins - 1)
        means = [float(np.mean(r[idx == b]) / s) if np.any(idx == b) else float("nan") for b in range(bins)]
        lines.append(f"  {k}: edges {', '.join(_fmt(a) for a in q)}")
        lines.append("    all: " + ", ".join(f"{m:+.2e}" for m in means))
        if symmetry and float(np.min(v)) < 0.0 < float(np.max(v)):
            split = _sign_split(np.asarray(v, float), r, s, bins)
            if split:
                lines.append(split)
    return "\n".join(lines)


def _rename_expr(expr_str: str, mapping: dict) -> str:
    """Simultaneously replace identifier tokens according to `mapping` (word-boundary safe)."""
    if not mapping or not expr_str:
        return expr_str
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")\b")
    return pat.sub(lambda m: mapping[m.group(0)], expr_str)


def build_user_prompt(
    task,
    status: str,
    best_struct: dict,
    vocab,
    tried_terms,
    tried_transforms,
    round_no: int,
    max_terms: int = 6,
    *,
    missing_var_hint: str = "neutral",
    anonymize: bool = False,
    include_description: bool = True,
    symmetry_hint: bool = False,
) -> str:
    """Build M3 prompt with configurable ablation controls.

    - missing_var_hint:
        "neutral" (default, benchmark-agnostic): lists unused inputs without assuming all inputs are relevant;
        "strict": explicitly requests half of terms involve unused inputs;
        "off": omits unused-input commentary.
    - anonymize: maps features -> x0, x1, ... and target -> y (for memorization/contamination ablations).
    - include_description: include or strip the official problem description text.
    - symmetry_hint: add the even/odd residual split for inputs taking both signs.
    """
    rows = np.concatenate([task.fit, task.val])
    fwd_map = {f: f"x{i}" for i, f in enumerate(task.features)} if anonymize else {}
    tr_map = {**fwd_map, task.target: "y"} if anonymize else {}
    disp_features = [fwd_map.get(f, f) for f in task.features]
    disp_target = "y" if anonymize else task.target

    rng = "\n".join(
        f"  {fwd_map.get(k, k)}: min {_fmt(v[rows].min())}, max {_fmt(v[rows].max())}, mean {_fmt(v[rows].mean())}"
        for k, v in task.X.items()
    )
    yv = task.y[rows]
    base_terms = [t for t in vocab if t.source == "base"]
    if base_terms:
        base_disp = [_rename_expr(t.expr, fwd_map) for t in base_terms]
        v_note = "Terms already in base vocabulary: " + ", ".join(base_disp)
    else:
        v_note = "Base vocabulary is empty: every term must come from you."

    parts = []
    if include_description and not anonymize and task.description:
        parts.append(f"Problem description:\n{task.description}\n")
    parts.extend([
        f"Target: {disp_target} (min {_fmt(yv.min())}, max {_fmt(yv.max())}, std {_fmt(yv.std())})",
        f"Inputs:\n{rng}",
        f"\n{v_note}",
    ])

    if best_struct is not None:
        formula_str = best_struct.get("formula", "")
        disp_formula = _rename_expr(formula_str, fwd_map)
        used = best_struct.get("used_features") or []
        if not used and formula_str:
            try:
                e, _ = parse_sympy(formula_str, task.features)
                used = [f for f in task.features if f in {str(s) for s in e.free_symbols}]
            except Exception:
                used = []
        missing = [fwd_map.get(f, f) for f in task.features if f not in used]
        rho = float(best_struct.get("rho", float("inf")))
        val_nmse = best_struct.get("val_nmse")
        tr_name = _rename_expr(best_struct.get("transform", "identity"), tr_map)
        nmse_str = f"{val_nmse:.2e}" if isinstance(val_nmse, (int, float)) and np.isfinite(val_nmse) else "n/a"
        parts.append(
            f"\nCurrent best candidate (transform={tr_name}, validation NMSE={nmse_str}, "
            f"consistency ratio rho={rho:.3g}, verdict={status}):\n  {disp_formula}"
        )
        is_falsified = rho > 1.0
        if is_falsified:
            parts.append(
                f"IMPORTANT: Even if NMSE looks small, rho={rho:.3g} > 1 exceeds the data precision bound "
                "at the fitted parameters, so this fitted formula does NOT match the exact governing law."
            )
        if missing and is_falsified and missing_var_hint != "off":
            if missing_var_hint == "strict":
                parts.append(
                    f"MISSING VARIABLES: {missing} do NOT appear in the current best candidate, yet the candidate "
                    "exceeds the data precision bound (rho > 1). Do NOT anchor on single-variable patches: "
                    f"at least half of your proposed terms MUST involve {missing} (including couplings)."
                )
            else:
                parts.append(
                    f"Unused input variables (not present in current candidate): {missing}. "
                    "Note: some datasets include irrelevant/dummy inputs while others require unused variables "
                    "or nonlinear couplings—inspect the high-rho violation points below to decide."
                )

        witness = (best_struct or {}).get("witness") or []
        if witness:
            w_lines = ["Top violation points (highest pointwise error / tolerance ratio rho_i; exact equation must have rho_i <= 1):"]
            for w in witness[:5]:
                coords = ", ".join(f"{fwd_map.get(k, k)}={_fmt(w[k])}" for k in task.features if k in w)
                w_lines.append(f"  rho_i={w['rho_i']:.3g} at {coords}, {disp_target}={_fmt(w['y'])}")
            parts.append("\n" + "\n".join(w_lines))

        if round_no > 1 or not missing or missing_var_hint == "off":
            rtxt = _residual_profile(task, formula_str, symmetry=symmetry_hint)
            if rtxt:
                if anonymize:
                    for orig, anon in fwd_map.items():
                        rtxt = re.sub(rf"^  {re.escape(orig)}:", f"  {anon}:", rtxt, flags=re.M)
                parts.append("\nResidual / std(y) binned by input:\n" + rtxt)

    if tried_terms:
        disp_tried = [_rename_expr(t, fwd_map) for t in tried_terms]
        parts.append("\nTerms already tried (do not repeat):\n" + "\n".join(f"  {t}" for t in disp_tried))
    if tried_transforms:
        parts.append("\nTransforms already tried:\n" + "\n".join(f"  {_rename_expr(t, tr_map)}" for t in tried_transforms))

    ask_n = max_terms if best_struct is not None else 2 * max_terms
    z_note = ' (use "z_out" for the transformed target in "inverse" since "z" is an input variable)' if "z" in disp_features else ""
    parts.append(
        f"\nRound {round_no}. Propose up to {ask_n} new term templates and optionally up to 2 reversible "
        f"target transforms z = T(y, x){z_note} if the equation is multiplicative/rational/nested. JSON only."
    )
    return "\n".join(parts)


def _math_only(expression, symbols):
    tree = ast.parse(expression.strip().replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS or node.keywords:
                raise ValueError("Unsupported function")
        elif isinstance(node, ast.Name):
            if node.id not in symbols and node.id not in FUNCS:
                raise ValueError(f"Unknown symbol: {node.id}")
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Expected a numeric constant")
        elif not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load,
                                   ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)):
            raise ValueError("Expected an arithmetic expression")


def parse(text: str, features, source: str = "llm"):
    """Parse term templates from an LLM JSON reply."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return [], ["no JSON object"]
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return [], [f"bad JSON: {exc}"]
    terms, errors = [], []
    raw_terms = data.get("terms")
    if raw_terms is not None and not isinstance(raw_terms, list):
        errors.append("terms field is not a list")
        raw_terms = []
    for item in (raw_terms or [])[:12]:
        try:
            if not isinstance(item, dict) or "term" not in item:
                raise ValueError("term entry must be an object with 'term'")
            expr = str(item["term"]).replace("^", "**")
            params = item.get("params") or {}
            names = sorted(params) if isinstance(params, dict) else []
            names = [n for n in ("k1", "k2") if n in names or re.search(rf"\b{n}\b", expr)]
            lo = [float(params.get(n, [-np.inf, np.inf])[0]) for n in names]
            hi = [float(params.get(n, [-np.inf, np.inf])[1]) for n in names]
            lo, hi = [min(a, b) for a, b in zip(lo, hi)], [max(a, b) for a, b in zip(lo, hi)]
            _math_only(expr, set(features) | set(names))
            terms.append(make_term(expr, features, names, lo, hi, source=source))
        except Exception as exc:
            errors.append(f"term {item!r:.100}: {exc}")
    return terms, errors


def parse_proposal_json(text: str, task, source: str) -> Proposal:
    """Parse both term templates and optional reversible target transforms from an LLM JSON reply."""
    terms, errors = parse(text, task.features, source=source)
    transforms = []
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            raw_trs = data.get("transforms")
            if raw_trs is not None and not isinstance(raw_trs, list):
                errors.append("transforms field is not a list")
                raw_trs = []
            Xf = {k: v[task.fit] for k, v in task.X.items()}
            yf = task.y[task.fit]
            for item in (raw_trs or [])[:2]:
                try:
                    if not isinstance(item, dict) or "expr" not in item:
                        raise ValueError("transform entry must be an object with 'expr'")
                    expr = str(item["expr"])
                    inv = item.get("inverse")
                    symbols = set(task.features) | {task.target, "y", "z", "z_out"}
                    _math_only(expr, symbols)
                    if inv:
                        _math_only(inv, symbols)
                    transforms.append(
                        make_transform(expr, task.features, Xf, yf, target_name=task.target, inverse_str=inv)
                    )
                except Exception as exc:
                    errors.append(f"transform {item!r:.100}: {exc}")
        except json.JSONDecodeError:
            pass
    return Proposal(terms=terms, transforms=transforms, parse_errors=errors, raw_text=text)


class LLMProposer(Proposer):
    def __init__(
        self,
        client,
        per_round: int = 6,
        *,
        missing_var_hint: str = "neutral",
        anonymize: bool = False,
        include_description: bool = True,
        symmetry_hint: bool = False,
    ):
        self.client = client
        self.per_round = int(per_round)
        self.missing_var_hint = missing_var_hint
        self.anonymize = bool(anonymize)
        self.include_description = bool(include_description)
        self.symmetry_hint = bool(symmetry_hint)

    def propose(self, task, status, best_struct, vocab, tried_terms, tried_transforms, round_no: int,
                archive_dir=None, deadline: float = None) -> Proposal:
        prompt = build_user_prompt(
            task,
            status,
            best_struct,
            vocab,
            tried_terms,
            tried_transforms,
            round_no,
            self.per_round,
            missing_var_hint=self.missing_var_hint,
            anonymize=self.anonymize,
            include_description=self.include_description,
            symmetry_hint=self.symmetry_hint,
        )
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        text, usage = self.client.chat(messages, archive_dir, f"r{round_no:02d}", deadline=deadline)
        parse_text = text
        if self.anonymize:

            inv_map = {f"x{i}": f for i, f in enumerate(task.features)}
            inv_map.update(y=task.target, z="z_out")
            parse_text = _rename_expr(text, inv_map)
        prop = parse_proposal_json(parse_text, task, source=f"llm_r{round_no}")
        prop.raw_text = text
        prop.usage = usage
        if not prop.terms and not prop.transforms and prop.parse_errors:
            raise LLMResponseError("unusable_proposal", usage, details=prop.parse_errors)
        return prop
