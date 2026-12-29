"""Weighted solver equivalence without overflowing finite design columns."""
import numpy as np

from sr_cert.certify import _weighted_lstsq, _cheb


def test_weighted_lstsq_matches_normalized_reference():
    x = np.linspace(0.1, 0.99, 40)
    normalized = np.column_stack([x, np.ones(len(x))])
    A = normalized * np.array([np.finfo(float).max, 1.0])
    target = 600.0*x + 2.0 + np.sin(x)*0.01
    tau = np.linspace(0.001, 0.02, len(x))
    reference = np.linalg.lstsq(normalized / tau[:, None], target / tau, rcond=None)[0]
    with np.errstate(over='raise', invalid='raise'):
        result = _weighted_lstsq(A, target, tau)
    np.testing.assert_allclose(result*np.array([np.finfo(float).max, 1.0]), reference,
                               rtol=1e-10, atol=1e-10)


def test_chebyshev_correction_is_invariant_to_column_units():
    x = np.linspace(0.1, 0.99, 40)
    normalized = np.column_stack([x, np.ones(len(x))])
    scale = np.array([np.finfo(float).max, 1.0])
    A = normalized * scale
    residual = 3*x + 0.2*np.sin(8*x)
    tau = np.linspace(0.001, 0.02, len(x))
    with np.errstate(over='raise', invalid='raise'):
        expected = _cheb(normalized, residual, tau)
        observed = _cheb(A, residual, tau)*scale
    np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-9)
