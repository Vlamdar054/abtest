"""Перевірки: статистичні функції, інваріантність bootstrap, узгодженість відповідей."""
import numpy as np
import pytest
from scipy import stats

import core


# Статистичні методи та інтервали
def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, 300), rng.normal(0.3, 2, 400)
    assert np.isclose(core.welch(x, y)["p"], stats.ttest_ind(y, x, equal_var=False).pvalue)


def test_student_ttest_matches_scipy():
    rng = np.random.default_rng(10)
    x, y = rng.normal(0, 1, 80), rng.normal(0.2, 1.1, 95)
    actual = core.student_ttest(x, y)
    expected = stats.ttest_ind(y, x, equal_var=True)
    assert np.isclose(actual["p"], expected.pvalue)
    assert np.isclose(actual["statistic"], expected.statistic)
    assert actual["df"] == len(x) + len(y) - 2


def test_proportion_z_equals_chi2_p():
    rng = np.random.default_rng(1)
    x, y = rng.random(500) < 0.4, rng.random(600) < 0.45
    r = core.prop(x, y)
    assert np.isclose(r["p"], r["chi2_p"])


def test_adjusted_ci_is_wider():
    d = np.random.default_rng(2).normal(0, 1, 5000)
    lo, hi = core.ci_from(d, core.ALPHA)
    alo, ahi = core.ci_from(d, core.ALPHA / core.N_PRIMARY)
    assert alo < lo and ahi > hi


# Відтворюваність bootstrap
@pytest.mark.parametrize("batch", [1, 7, 100])
def test_mean_bootstrap_invariant_to_batch(monkeypatch, batch):
    rng = np.random.default_rng(3)
    x, y = rng.poisson(20, 600).astype(float), rng.poisson(20, 500).astype(float)
    monkeypatch.setattr(core, "BATCH", 25)
    ref = core.boot_mean_diffs(x, y, n_boot=300, seed=11)
    monkeypatch.setattr(core, "BATCH", batch)
    assert np.array_equal(core.boot_mean_diffs(x, y, n_boot=300, seed=11), ref)


@pytest.mark.parametrize("batch", [1, 13])
def test_bootstrap_test_invariant_to_batch(monkeypatch, batch):
    rng = np.random.default_rng(4)
    x, y = rng.poisson(20, 300).astype(float), rng.poisson(21, 300).astype(float)
    monkeypatch.setattr(core, "BATCH", 25)
    ref = core.boot_test_p(x, y, n_boot=200, seed=5)
    monkeypatch.setattr(core, "BATCH", batch)
    assert core.boot_test_p(x, y, n_boot=200, seed=5) == ref


# Формат відповідей
def test_answers_text_for_significant_retention():
    res = {
        "sum_gamerounds": {"significant": False, "p_adj": 1.0, "diff": -1.1},
        "retention_1": {"significant": False, "p_adj": 0.22, "diff": -0.005},
        "retention_7": {"significant": True, "p_adj": 0.0047, "diff": -0.0082},
    }
    lines = core.answers(res)
    assert lines[0].startswith("1. ") and lines[0].split("? ")[1].startswith("Ні")
    assert "gate_40 нижче на 0,82 п.п." in lines[2]
    assert "0,0047" in lines[2]


# Перевірки некоректних даних
def test_invalid_dataset_stops_analysis(tmp_path):
    import pandas as pd

    frame = pd.DataFrame({
        "userid": [1, 2], "version": ["gate_30", "other"],
        "sum_gamerounds": [1, 2], "retention_1": [0, 1], "retention_7": [0, 1],
    })
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(SystemExit):
        core.load_and_check(path)


@pytest.mark.parametrize("user_id", [1.5, float("inf")])
def test_invalid_userid_stops_analysis(tmp_path, user_id):
    import pandas as pd

    frame = pd.DataFrame({
        "userid": [user_id, 2], "version": ["gate_30", "gate_40"],
        "sum_gamerounds": [1, 2], "retention_1": [0, 1], "retention_7": [0, 1],
    })
    path = tmp_path / "bad_userid.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(SystemExit):
        core.load_and_check(path)


# Результати симуляцій
def test_simulation_record_includes_mc_error_for_each_family(monkeypatch):
    monkeypatch.setattr(core, "ITER_AA", 2)
    monkeypatch.setattr(core, "ITER_WVB", 2)
    monkeypatch.setattr(core, "ITER_OUT", 2)
    monkeypatch.setattr(core, "SIM_N", 80)
    monkeypatch.setattr(core, "N_BOOT_SIM", 10)
    df, _ = core.load_and_check(core.DATA)
    result = core.simulate(df)
    assert set(result["mc_se_aa"]) == {"sum_gamerounds", "retention_1", "retention_7"}
    assert set(result["mc_se_aa_bonferroni"]) == set(result["mc_se_aa"])
    assert set(result["mc_se_power_welch"]) == {"1", "3", "5", "10"}
    assert all("mc_se_welch" in row and "mc_se_bootstrap" in row
               for row in result["welch_vs_bootstrap"].values())
    assert all("mc_se_welch" in row and "mc_se_bootstrap" in row
               for row in result["outliers"].values())
