"""Prepare a reference equation for blind grading after the search has finished."""

import re

import numpy as np
from scipy.optimize import least_squares

from .data import benchmark_rows


def _starting_points(size):
    for value in (0.1, 0.5, 1.0, 2.0):
        yield np.full(size, value)
    for index in range(size):
        start = np.full(size, 0.5)
        start[index] = 0.01
        yield start
    generator = np.random.default_rng(0)
    yield from np.exp(generator.uniform(np.log(0.01), np.log(2.0), (4, size)))


def _fit_constants(expression, names, train, symbols):
    data = dict(zip(symbols, train.T, strict=True))
    output = train[:, 0]

    def errors(parameters):
        values = {key: np.full(len(output), value) for key, value in zip(names, parameters, strict=True)}
        return expression.eval(data | values).ravel() - output

    fits = (least_squares(errors, start, bounds=(0, np.inf), max_nfev=5000).x
            for start in _starting_points(len(names)))
    return min(fits, key=lambda candidate: np.mean(np.square(errors(candidate))))


def reference_for(root, task):
    import h5py
    import sr_harness_engine as engine

    for group, row in benchmark_rows(root, ["expression", "symbols"]):
        if row["name"] != task:
            continue
        symbols = row["symbols"]
        text = re.sub(r"\bAbs\s*\(", "abs(", row["expression"]).replace("^", "**")
        for symbol in symbols:
            text = re.sub(rf"\b{re.escape(symbol)}\(t\)", symbol, text)
        for symbol, value in (("pi", np.pi), ("e", np.e)):
            if symbol not in symbols:
                text = re.sub(rf"\b{symbol}\b", str(value), text)
        if group == "lsr_synth/chem_react":
            suffix = r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?_[A-Za-z_]\w*"
            index = iter(range(len(text)))
            text = re.sub(suffix, lambda match: f"__C{next(index)}", text)
        expression = engine.parse(text)
        variables = {node.name for node in expression.iter_preorder() if isinstance(node, engine.Variable)}
        unknown = sorted(variables.difference(symbols))
        if unknown:
            if group not in {"lsr_synth/phys_osc", "lsr_synth/chem_react"}:
                raise ValueError(f"Unresolved reference symbols in {task}: {unknown}")
            with h5py.File(root / "lsr_bench_data.hdf5", "r") as data:
                train = data[f"{group}/{task}/train"][:].astype(float)
            constants = _fit_constants(expression, unknown, train, symbols)
            for symbol, value in zip(unknown, constants, strict=True):
                text = re.sub(rf"\b{re.escape(symbol)}\b", repr(float(value)), text)
            expression = engine.parse(text)
        return expression.to_str().strip()
    raise ValueError(f"Missing reference for {task}")
