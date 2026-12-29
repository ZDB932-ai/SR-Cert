"""Discovery data, independent of reference equations and benchmark test splits."""

import ast
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def split(n):
    order = np.random.default_rng(20261120).permutation(n)
    n_cert = int(round(0.2 * n))
    cert, rest = np.sort(order[:n_cert]), order[n_cert:]
    rest = rest[np.random.default_rng(42).permutation(len(rest))]
    n_fit = int(round(0.8 * len(rest)))
    return np.sort(rest[:n_fit]), np.sort(rest[n_fit:]), cert


@dataclass
class Task:
    name: str
    features: list[str]
    target: str
    description: str
    X: dict[str, np.ndarray]
    y: np.ndarray
    fit: np.ndarray
    val: np.ndarray
    cert: np.ndarray
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_arrays(cls, name, inputs, values, target="y", description=""):
        names = [*inputs, target]
        if not inputs or target in inputs or not all(key.isidentifier() for key in names):
            raise ValueError("Use distinct variable names that are valid identifiers")
        features = {key: np.asarray(column, dtype=float) for key, column in inputs.items()}
        output = np.asarray(values, dtype=float)
        if output.ndim != 1 or len(output) < 5:
            raise ValueError("Expected at least five rows with a single target")
        for column in [*features.values(), output]:
            if column.shape != output.shape or not np.isfinite(column).all():
                raise ValueError("All columns must be finite and have the same length")
        return cls(name, list(features), target, description, features, output, *split(len(output)))


def load_csv(path, target, description=""):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or target not in reader.fieldnames:
            raise ValueError(f"Missing target column: {target}")
        columns = {key: [] for key in reader.fieldnames}
        for row in reader:
            for key in columns:
                columns[key].append(float(row[key]))
    values = columns.pop(target)
    return Task.from_arrays(Path(path).stem, columns, values, target, description)


def benchmark_rows(root, columns):
    import pyarrow.parquet as parquet

    for path in sorted((Path(root) / "data").glob("lsr_*.parquet")):
        suite = path.stem.split("-")[0]
        group = suite.replace("lsr_synth_", "lsr_synth/")
        for row in parquet.read_table(path, columns=["name", *columns]).to_pylist():
            yield group, row


def load_benchmark(root, name):
    import h5py

    columns = ["symbols", "symbol_descs", "symbol_properties"]
    roles = {"O": "Output", "V": "Input Variable"}
    for group, row in benchmark_rows(root, columns):
        if row["name"] != name:
            continue
        symbols, descriptions, properties = [
            ast.literal_eval(row[key]) if isinstance(row[key], str) else row[key] for key in columns
        ]
        description = "\n".join(
            f"{symbol} ({roles.get(role, 'Unknown')}): {text}"
            for symbol, text, role in zip(symbols, descriptions, properties, strict=True)
        )
        with h5py.File(Path(root) / "lsr_bench_data.hdf5", "r") as data:
            train = data[f"{group}/{name}/train"][:]
        inputs = dict(zip(symbols[1:], train[:, 1:].T, strict=True))
        return Task.from_arrays(name, inputs, train[:, 0], symbols[0], description)
    raise ValueError(f"Task {name!r} not found under {root}/data")
