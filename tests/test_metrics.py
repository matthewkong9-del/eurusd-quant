"""Unit tests for evaluation.metrics.qlike."""
import numpy as np

from evaluation.metrics import qlike


def test_zero_when_forecast_equals_realised():
    rv = np.array([1e-4, 2e-4, 3e-4, 5e-4])
    assert np.isclose(qlike(rv, rv), 0.0)


def test_hand_computed_three_points():
    rv = np.array([1.0, 2.0, 4.0])
    f = np.array([2.0, 2.0, 2.0])
    vals = [rv[i] / f[i] - np.log(rv[i] / f[i]) - 1.0 for i in range(3)]
    assert np.isclose(qlike(rv, f), float(np.mean(vals)))


def test_minimum_at_true_variance():
    # realised = true_var * chi2(4)/4 has mean true_var; the QLIKE loss at
    # forecast == true_var must beat 0.5x and 2x true_var
    rng = np.random.default_rng(7)
    n = 200_000
    true_var = 1e-4
    rv = true_var * rng.chisquare(4, n) / 4
    l_true = qlike(rv, np.full(n, true_var))
    l_half = qlike(rv, np.full(n, 0.5 * true_var))
    l_double = qlike(rv, np.full(n, 2.0 * true_var))
    assert l_true < l_half, f"{l_true} >= {l_half}"
    assert l_true < l_double, f"{l_true} >= {l_double}"
