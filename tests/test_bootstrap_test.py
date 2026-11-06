import numpy as np
import pandas as pd
import pytest

from src.bootstrap import bootstrap_mean_test
from src.simulations import compare_welch_bootstrap


def _data(seed=1, n=200, shift=0.0):
    rng = np.random.default_rng(seed)
    return rng.poisson(10, n).astype(float), rng.poisson(10, n).astype(float) + shift


def test_p_value_in_unit_interval_and_finite_correction():
    a, b = _data()
    r = bootstrap_mean_test(a, b, n_boot=199, seed=3)
    assert 0 <= r["p_value"] <= 1
    assert r["p_value"] >= 1 / 200                      # (k+1)/(B+1) не буває 0
    assert r["p_value"] == (r["extreme_count"] + 1) / 200  # B враховано у знаменнику


def test_reproducible_with_same_seed_and_batch_independent_inputs():
    a, b = _data()
    r1 = bootstrap_mean_test(a, b, n_boot=300, seed=5)
    r2 = bootstrap_mean_test(a, b, n_boot=300, seed=5)
    assert r1 == r2


def test_groups_resampled_independently_and_keep_sizes():
    # групи різного розміру: працює, і сильний ефект дає малий p
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 150)
    b = rng.normal(2, 1, 90)
    r = bootstrap_mean_test(a, b, n_boot=300, seed=1)
    assert r["p_value"] < 0.02
    # зсув груп не мутує вхід
    a_copy = a.copy()
    bootstrap_mean_test(a, b, n_boot=100, seed=1)
    assert np.array_equal(a, a_copy)


def test_strong_effect_rejects_and_no_effect_does_not_always_reject():
    a, b = _data(shift=5)
    assert bootstrap_mean_test(a, b, n_boot=300, seed=1)["p_value"] < 0.01
    a, b = _data(seed=9, shift=0)
    assert bootstrap_mean_test(a, b, n_boot=300, seed=1)["p_value"] > 0.01


def test_zero_variance_and_invalid_inputs():
    z = np.full(10, 3.0)
    assert bootstrap_mean_test(z, z.copy(), n_boot=100)["p_value"] == 1.0
    assert bootstrap_mean_test(z, z + 1, n_boot=100)["p_value"] == pytest.approx(1 / 101)
    with pytest.raises(ValueError):
        bootstrap_mean_test(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        bootstrap_mean_test(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        bootstrap_mean_test(*_data(), n_boot=10)


def _small_frame(n=2000, seed=4):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "userid": np.arange(n),
        "version": np.where(np.arange(n) % 2, "gate_40", "gate_30"),
        "sum_gamerounds": rng.poisson(10, n) * rng.integers(1, 4, n),
    })


def test_fpr_not_systematically_inflated_and_power_grows_same_samples():
    res = compare_welch_bootstrap(_small_frame(), effects=(0.5, 8), iterations=300,
                                  sample_size=100, n_boot=199, seed=7)
    # однакові ітерації для обох методів
    assert set(res.groupby(["scenario", "effect_rounds"])["iterations"].nunique()) == {1}
    aa = res[res["scenario"] == "A/A"].set_index("method")["rejection_rate"]
    assert aa.max() < 0.10                               # MC SE ≈ 0.013 -> запас
    pw = res[res["scenario"] == "Power"].pivot(index="effect_rounds", columns="method",
                                               values="rejection_rate")
    assert (pw.loc[8] > pw.loc[0.5]).all()
    assert (pw.loc[8] > 0.8).all()
    assert {"monte_carlo_se", "seed", "alpha", "sample_size_per_group"} <= set(res.columns)


def test_comparison_reproducible():
    kw = dict(effects=(2,), iterations=100, sample_size=50, n_boot=100, seed=3)
    r1 = compare_welch_bootstrap(_small_frame(), **kw)
    r2 = compare_welch_bootstrap(_small_frame(), **kw)
    pd.testing.assert_frame_equal(r1, r2)
