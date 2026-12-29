"""Compensated products and residuals across the binary64 exponent range."""
from fractions import Fraction
import math

import numpy as np

from sr_cert.errorbound import dd_dot_bounds, resid, two_prod


def exact(x):
    return Fraction.from_float(float(x))


def test_products_against_exact_rational_arithmetic():
    rng = np.random.default_rng(20261204)
    exponents = [-1073, -1022, -900, -500, -27, 0, 27, 500, 900, 1024]
    operands = [0.0, np.finfo(float).max, -np.finfo(float).max,
                1.797686496379137e308, 3.34e-306]
    for exponent in exponents:
        operands.extend(np.ldexp(rng.uniform(0.5, 1, 5), exponent))
        operands.extend(-np.ldexp(rng.uniform(0.5, 1, 5), exponent))
    a, b = np.meshgrid(operands, operands)
    a, b = a.ravel(), b.ravel()
    with np.errstate(over='ignore', under='ignore'):
        products = a * b
    valid = np.isfinite(products)
    a, b = a[valid], b[valid]
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        p, e = two_prod(a, b)
    assert np.isfinite(p).all() and np.isfinite(e).all()
    tiny = exact(np.nextafter(0.0, 1.0))
    for av, bv, pv, ev in zip(a, b, p, e):
        assert abs(exact(av) * exact(bv) - exact(pv) - exact(ev)) <= tiny


def test_large_basis_small_coefficient_residual():
    basis = np.array([1.797686496379137e308, np.finfo(float).max, 1e300])
    coefficient = np.array([3.34e-306])
    target = basis * coefficient[0]
    with np.errstate(over='raise', invalid='raise'):
        result = resid(basis[:, None], coefficient, target)
    expected = np.array([float(exact(x) * exact(coefficient[0]) - exact(y))
                         for x, y in zip(basis, target)])
    np.testing.assert_array_equal(result, expected)


def test_dot_bounds_enclose_exact_cancellation():
    a = np.array([np.finfo(float).max, -np.finfo(float).max,
                  1.797686496379137e308, np.nextafter(0.0, 1.0)])
    b = np.array([3.34e-306, 3.34e-306, 2.17e-306, 0.5])
    reference = sum((exact(x) * exact(y) for x, y in zip(a, b)), Fraction(0))
    lo, hi = dd_dot_bounds(a, b)
    assert math.isfinite(lo) and math.isfinite(hi)
    assert exact(lo) <= reference <= exact(hi)
