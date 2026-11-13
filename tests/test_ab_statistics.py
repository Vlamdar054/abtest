import numpy as np
import pytest
from scipy import stats

from ab.statistics import bonferroni_adjust, srm_test, student_ttest, two_proportion_ztest, welch_ttest


def test_welch_matches_scipy_including_direction_and_df():
    a = np.array([2, 4, 5, 9, 12, 16], dtype=float)
    b = np.array([3, 7, 8, 14, 17], dtype=float)
    actual = welch_ttest(a, b)
    expected = stats.ttest_ind(b, a, equal_var=False)
    assert actual["difference_b_minus_a"] == pytest.approx(b.mean() - a.mean())
    assert actual["t_statistic"] == pytest.approx(expected.statistic, abs=1e-12)
    assert actual["degrees_freedom"] == pytest.approx(expected.df, abs=1e-12)
    assert actual["p_value"] == pytest.approx(expected.pvalue, abs=1e-12)


def test_student_matches_scipy_for_equal_variance_case():
    a = np.array([10, 11, 12, 13, 14], dtype=float)
    b = np.array([12, 13, 14, 15, 16], dtype=float)
    actual = student_ttest(a, b)
    expected = stats.ttest_ind(b, a, equal_var=True)
    assert actual["t_statistic"] == pytest.approx(expected.statistic, abs=1e-12)
    assert actual["p_value"] == pytest.approx(expected.pvalue, abs=1e-12)
    assert actual["degrees_freedom"] == 8


def test_zero_variance_and_small_sample_are_explicit():
    same = welch_ttest(np.ones(3), np.ones(4))
    different = welch_ttest(np.ones(3), np.ones(4) * 2)
    assert same["p_value"] == 1
    assert same["ci_low"] == same["ci_high"] == 0
    assert different["p_value"] == 0
    assert different["t_statistic"] is None
    with pytest.raises(ValueError):
        welch_ttest(np.array([1]), np.array([2, 3]))
    with pytest.raises(ValueError):
        student_ttest(np.array([1, np.nan]), np.array([2, 3]))


def test_two_proportion_z_squared_matches_uncorrected_chi_square():
    a = np.array([1] * 40 + [0] * 60)
    b = np.array([1] * 32 + [0] * 68)
    result = two_proportion_ztest(a, b)
    table = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
    chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
    assert result["z_statistic"] ** 2 == pytest.approx(chi2, abs=1e-12)
    assert result["p_value"] == pytest.approx(p_value, abs=1e-12)
    assert result["difference_b_minus_a"] == pytest.approx(-0.08)


def test_proportion_boundaries_and_invalid_inputs():
    result = two_proportion_ztest(np.zeros(5), np.zeros(7))
    assert result["p_value"] == 1
    assert result["ci_low"] == result["ci_high"] == 0
    assert result["cohen_h"] == 0
    with pytest.raises(ValueError):
        two_proportion_ztest(np.array([0, 2]), np.array([0, 1]))
    with pytest.raises(ValueError):
        two_proportion_ztest(np.array([0, np.nan]), np.array([0, 1]))


def test_bonferroni_uses_explicit_or_observed_family_size():
    adjusted = bonferroni_adjust([0.01, 0.04, 0.5])
    assert adjusted["number_of_tests"] == 3
    assert adjusted["alpha_adjusted"] == pytest.approx(0.05 / 3)
    assert adjusted["p_adjusted"] == pytest.approx([0.03, 0.12, 1.0])
    explicit = bonferroni_adjust([0.01], family_size=3)
    assert explicit["p_adjusted"] == pytest.approx([0.03])


def test_srm_respects_expected_ratio_and_uses_diagnostic_alpha():
    result = srm_test(50_000, 50_000)
    assert result["p_value"] == pytest.approx(1.0)
    assert not result["srm_detected"]
    unequal = srm_test(60_000, 40_000, expected_ratio=(0.5, 0.5))
    assert unequal["srm_detected"]
    assert unequal["p_value"] < 0.001
