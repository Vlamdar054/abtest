import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data_preprocessing import make_zscore_sensitivity_sample
from src.stat_metrics import srm_test, student_ttest


def _frame(values_a, values_b):
    n_a, n_b = len(values_a), len(values_b)
    return pd.DataFrame({
        "userid": np.arange(n_a + n_b),
        "version": ["gate_30"] * n_a + ["gate_40"] * n_b,
        "sum_gamerounds": list(values_a) + list(values_b),
        "retention_1": 0, "retention_7": 0,
    })


def test_zscore_removes_only_extreme_and_keeps_raw():
    rng = np.random.default_rng(1)
    df = _frame(list(rng.poisson(20, 500)) + [50_000], list(rng.poisson(20, 500)))
    before = df.copy()
    filtered, s = make_zscore_sensitivity_sample(df, threshold=3.0)
    pd.testing.assert_frame_equal(df, before)              # RAW не змінено
    assert s["removed_rows"] == len(df) - len(filtered) >= 1
    assert s["removed_gate_30"] + s["removed_gate_40"] == s["removed_rows"]
    assert 50_000 not in filtered["sum_gamerounds"].values
    z = np.abs((filtered["sum_gamerounds"] - df["sum_gamerounds"].mean()) / df["sum_gamerounds"].std(ddof=1))
    assert (z <= 3.0).all()


def test_zscore_threshold_is_strict_and_validated():
    df = _frame([1, 2, 3, 4], [1, 2, 3, 4])
    _, s_low = make_zscore_sensitivity_sample(df, threshold=0.5)
    assert s_low["removed_rows"] > 0
    with pytest.raises(ValueError):
        make_zscore_sensitivity_sample(df, threshold=0)


def test_zscore_zero_variance_removes_nothing():
    df = _frame([5, 5, 5], [5, 5, 5])
    filtered, s = make_zscore_sensitivity_sample(df)
    assert len(filtered) == 6 and s["removed_rows"] == 0


def test_student_matches_scipy_equal_var():
    rng = np.random.default_rng(2)
    a, b = rng.normal(10, 3, 80), rng.normal(11, 3, 120)
    r = student_ttest(a, b)
    ref = stats.ttest_ind(b, a, equal_var=True)
    assert r["p_value"] == pytest.approx(ref.pvalue)
    assert r["t_statistic"] == pytest.approx(ref.statistic)
    assert r["degrees_freedom"] == 198
    assert r["ci_low"] < r["difference"] < r["ci_high"]


def test_student_edge_cases():
    r = student_ttest(np.ones(5), np.ones(5))
    assert r["p_value"] == 1.0
    with pytest.raises(ValueError):
        student_ttest(np.array([1.0]), np.array([1.0, 2.0]))


def test_srm_detects_imbalance_and_respects_ratio():
    assert srm_test(5000, 5000)["srm_detected"] is False
    r = srm_test(5200, 4800)
    assert r["expected_a"] == 5000 and r["chi2_statistic"] == pytest.approx(16.0)
    assert r["srm_detected"] is True
    # той самий розподіл узгоджений з очікуванням 52:48
    assert srm_test(5200, 4800, expected_ratio=(52, 48))["srm_detected"] is False
    with pytest.raises(ValueError):
        srm_test(10, 10, expected_ratio=(1, 0))
