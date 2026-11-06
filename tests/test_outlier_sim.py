import numpy as np
import pandas as pd
import pytest

from src.outlier_simulations import _draw_pair, check_outlier_presence, run_outlier_simulation
from src.stat_metrics import levene_test, srm_test
from src.data_preprocessing import make_zscore_sensitivity_sample

OUT = 49_854


def make_df(with_outlier=True):
    rng = np.random.default_rng(5)
    n = 600
    r = np.minimum((rng.pareto(1.5, 2 * n) * 5).astype(int), 3000)
    if with_outlier:
        r[0] = OUT
    return pd.DataFrame({"userid": np.arange(2 * n), "version": ["gate_30"] * n + ["gate_40"] * n,
                         "sum_gamerounds": r, "retention_1": 0, "retention_7": 0})


def test_presence_check_reports_group_and_raises_if_absent():
    info = check_outlier_presence(make_df(), OUT)
    assert info["count"] == 1 and info["groups"] == {"gate_30": 1}
    with pytest.raises(ValueError):
        check_outlier_presence(make_df(False), OUT)


def test_symmetric_has_exactly_one_outlier_in_each_group_and_size():
    rng = np.random.default_rng(1)
    clean = np.arange(1, 100, dtype=float)
    for _ in range(20):
        a, b = _draw_pair(rng, "symmetric", 3.0, clean, clean, 200, float(OUT))
        assert len(a) == len(b) == 200
        assert (a == OUT).sum() == 1 and (b == OUT).sum() == 1


def test_asymmetric_one_outlier_total_and_group_is_random():
    rng = np.random.default_rng(2)
    clean = np.arange(1, 100, dtype=float)
    where = []
    for _ in range(200):
        a, b = _draw_pair(rng, "asymmetric", 0.0, clean, clean, 50, float(OUT))
        assert (a == OUT).sum() + (b == OUT).sum() == 1
        where.append(int((b == OUT).any()))
    assert 0.3 < np.mean(where) < 0.7


def test_effect_does_not_shift_outlier():
    rng = np.random.default_rng(3)
    clean = np.arange(1, 100, dtype=float)
    _, b = _draw_pair(rng, "symmetric", 10.0, clean, clean, 100, float(OUT))
    assert (b == OUT).sum() == 1 and b.min() >= 11


def test_simulation_reproducible_and_paired_stats_consistent():
    df = make_df()
    kw = dict(iterations=100, sample_size=100, n_boot=100, effects=(5,), seed=11, scenarios=["C", "E_C_plus5"])
    r1, r2 = run_outlier_simulation(df, **kw), run_outlier_simulation(df, **kw)
    pd.testing.assert_frame_equal(r1, r2)
    for _, r in r1.iterrows():
        assert r["both_reject"] + r["only_welch_rejects"] + r["only_bootstrap_rejects"] + r["neither_rejects"] == 100
        assert r["paired_diff_welch_minus_boot"] == pytest.approx(r["rate_welch"] - r["rate_bootstrap"])
        assert r["paired_mc_se"] >= 0
    assert r1.loc[0, "metric_type"] == "FPR"
    assert r1.loc[1, "metric_type"] == "Power"


def test_asymmetric_not_labelled_as_nominal_fpr():
    r = run_outlier_simulation(make_df(), iterations=100, sample_size=100, n_boot=100, scenarios=["D"])
    assert "NOT nominal FPR" in r.loc[0, "metric_type"]


def test_levene_and_validation():
    rng = np.random.default_rng(0)
    assert levene_test(rng.normal(0, 1, 300), rng.normal(0, 5, 300))["unequal_variances"] is True
    assert levene_test(np.ones(5), np.ones(5))["p_value"] == 1.0
    with pytest.raises(ValueError):
        srm_test(10, 10, alpha=1.5)
    with pytest.raises(ValueError):
        srm_test(10, 10, expected_ratio=(float("nan"), 1))
    with pytest.raises(ValueError):
        make_zscore_sensitivity_sample(make_df(), threshold=float("inf"))
