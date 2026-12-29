"""Functional agreement on observed support and prescribed independent-input probes."""
import numpy as np


def probes(inputs, n=2000, seed=20261121, *, preserve_zero_endpoint=True):
    rng = np.random.default_rng(seed)
    box, wide = {}, {}
    for name, values in inputs.items():
        low, high = float(min(values)), float(max(values))
        width = high - low
        box[name] = rng.uniform(low, high, n)
        left, right = low - 0.5 * width, high + 0.5 * width
        if low > 0 or (preserve_zero_endpoint and low == 0):
            left = max(left, low / 4)
        if high < 0 or (preserve_zero_endpoint and high == 0):
            right = min(right, high / 4)
        wide[name] = rng.uniform(left, right, n)
    return {'box': box, 'wide': wide}
