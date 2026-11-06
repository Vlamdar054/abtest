import numpy as np

from src.bootstrap import bootstrap_mean_difference, bootstrap_proportion_difference
from src.stat_metrics import bonferroni_adjust, two_proportion_ztest, welch_ttest


def test_welch_returns_difference_in_b_minus_a_direction():
    a = np.array([1, 2, 3, 4, 5], dtype=float)
    b = np.array([2, 3, 4, 5, 6], dtype=float)
    result = welch_ttest(a, b)
    assert result["difference"] == 1.0
    assert 0 <= result["p_value"] <= 1
    assert result["ci_low"] < result["ci_high"]


def test_two_proportion_ztest_direction():
    a = np.array([0, 0, 1, 0, 0, 1])
    b = np.array([1, 1, 1, 0, 1, 1])
    result = two_proportion_ztest(a, b)
    assert result["difference"] > 0
    assert result["rate_b"] > result["rate_a"]


def test_bootstrap_mean_ci_contains_point_estimate_for_simple_data():
    a = np.array([1, 2, 3, 4, 5], dtype=float)
    b = np.array([2, 3, 4, 5, 6], dtype=float)
    result = bootstrap_mean_difference(a, b, n_boot=500, seed=7, batch_size=10)
    assert result["ci_low"] <= result["estimate"] <= result["ci_high"]


def test_bootstrap_proportion_returns_valid_interval():
    a = np.array([0, 0, 1, 0, 1, 0])
    b = np.array([1, 1, 1, 0, 1, 1])
    result = bootstrap_proportion_difference(a, b, n_boot=500, seed=7)
    assert -1 <= result["ci_low"] <= result["ci_high"] <= 1


def test_bonferroni_adjustment():
    result = bonferroni_adjust([0.01, 0.03, 0.20], alpha=0.05)
    assert np.allclose(result["adjusted_p_values"], [0.03, 0.09, 0.6])
    assert abs(result["alpha_adjusted"] - (0.05 / 3)) < 1e-12
