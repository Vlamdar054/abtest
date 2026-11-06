import numpy as np
import pandas as pd

from src.analysis import run_full_analysis
from src.stat_metrics import chi_square_2x2


def make_small_dataset():
    rng = np.random.default_rng(15)
    n = 250
    a = pd.DataFrame({
        "userid": np.arange(1, n + 1),
        "version": "gate_30",
        "sum_gamerounds": rng.poisson(8, n),
        "retention_1": rng.binomial(1, 0.40, n),
        "retention_7": rng.binomial(1, 0.18, n),
    })
    b = pd.DataFrame({
        "userid": np.arange(n + 1, 2 * n + 1),
        "version": "gate_40",
        "sum_gamerounds": rng.poisson(9, n),
        "retention_1": rng.binomial(1, 0.41, n),
        "retention_7": rng.binomial(1, 0.17, n),
    })
    return pd.concat([a, b], ignore_index=True)


def test_full_analysis_returns_three_metrics_for_both_scenarios():
    results, iqr = run_full_analysis(make_small_dataset(), n_boot=200, seed=10)
    assert set(results["scenario"]) == {"RAW", "IQR_sensitivity", "ZScore_sensitivity"}
    assert len(results) == 9
    assert set(results["metric"]) == {"sum_gamerounds", "retention_1", "retention_7"}
    assert results["p_adjusted"].between(0, 1).all()
    assert iqr["removed_rows"] >= 0


def test_chi_square_handles_degenerate_all_zero_outcome():
    result = chi_square_2x2(np.zeros(20, dtype=int), np.zeros(22, dtype=int))
    assert result["p_value"] == 1.0


def test_analysis_contains_bootstrap_p_value_for_rounds_only():
    results, _ = run_full_analysis(make_small_dataset(), n_boot=200, seed=10)
    rounds = results[results["metric"] == "sum_gamerounds"]
    assert rounds["bootstrap_p_value"].between(0, 1).all()
    assert results.loc[results["metric"] != "sum_gamerounds", "bootstrap_p_value"].isna().all()
    assert results["ci_level"].eq(0.95).all()
