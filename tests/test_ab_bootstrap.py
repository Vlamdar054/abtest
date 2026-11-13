import numpy as np
import pytest

from ab.bootstrap import (
    bootstrap_location_differences,
    bootstrap_mean_test,
    bootstrap_proportion_difference,
)


def test_location_bootstrap_is_reproducible_and_batch_invariant():
    rng = np.random.default_rng(21)
    a = rng.integers(0, 8, size=47)
    b = rng.integers(0, 8, size=39) + 1
    one = bootstrap_location_differences(a, b, n_boot=503, seed=42, batch_size=1)
    other = bootstrap_location_differences(a, b, n_boot=503, seed=42, batch_size=37)
    repeated = bootstrap_location_differences(a, b, n_boot=503, seed=42, batch_size=37)
    assert one == other == repeated
    assert one["mean_difference"]["estimate"] == pytest.approx(np.mean(b) - np.mean(a))
    assert one["median_difference"]["estimate"] == pytest.approx(np.median(b) - np.median(a))
    assert one["mean_difference"]["ci_low"] <= one["mean_difference"]["ci_high"]
    assert one["median_difference"]["ci_low"] <= one["median_difference"]["ci_high"]


def test_bootstrap_mean_test_is_batch_invariant_and_finite_corrected():
    a = np.array([1, 2, 2, 3, 5, 8, 13], dtype=float)
    b = np.array([1, 1, 2, 3, 5, 8, 13], dtype=float)
    one = bootstrap_mean_test(a, b, n_boot=503, seed=42, batch_size=1)
    other = bootstrap_mean_test(a, b, n_boot=503, seed=42, batch_size=31)
    assert one == other
    assert one["p_value"] == (one["extreme_count"] + 1) / (one["n_boot"] + 1)


def test_bootstrap_parent_rng_consumption_does_not_depend_on_batch():
    a = np.arange(20, dtype=float)
    b = np.arange(20, dtype=float) + 0.5
    left_rng = np.random.default_rng(94)
    right_rng = np.random.default_rng(94)
    left_first = bootstrap_mean_test(a, b, n_boot=301, rng=left_rng, batch_size=7)
    left_second = bootstrap_mean_test(b, a, n_boot=301, rng=left_rng, batch_size=25)
    right_first = bootstrap_mean_test(a, b, n_boot=301, rng=right_rng, batch_size=25)
    right_second = bootstrap_mean_test(b, a, n_boot=301, rng=right_rng, batch_size=7)
    assert left_first == right_first
    assert left_second == right_second


def test_proportion_bootstrap_handles_boundaries_and_bad_inputs():
    zero = bootstrap_proportion_difference(np.zeros(8), np.zeros(9), n_boot=500)
    assert zero["estimate"] == 0
    assert zero["ci_low"] == zero["ci_high"] == 0
    with pytest.raises(ValueError):
        bootstrap_proportion_difference(np.array([0, 2]), np.array([0, 1]), n_boot=500)
    with pytest.raises(ValueError):
        bootstrap_location_differences(np.array([1]), np.array([2, 3]), n_boot=500)
    with pytest.raises(ValueError):
        bootstrap_mean_test(np.array([1, np.nan]), np.array([2, 3]), n_boot=500)


def test_null_centered_test_handles_zero_variance():
    same = bootstrap_mean_test(np.ones(5), np.ones(6), n_boot=199)
    different = bootstrap_mean_test(np.ones(5), np.ones(6) * 2, n_boot=199)
    assert same["p_value"] == 1
    assert different["p_value"] == pytest.approx(1 / 200)


def test_percentile_bootstrap_mean_ci_has_approximate_nominal_coverage():
    rng = np.random.default_rng(2026)
    true_difference = 0.5
    covered = 0
    repetitions = 160
    for repetition in range(repetitions):
        a = rng.normal(loc=0.0, scale=1.0, size=32)
        b = rng.normal(loc=true_difference, scale=1.0, size=35)
        result = bootstrap_location_differences(
            a, b, n_boot=400, confidence=0.95, seed=10_000 + repetition, batch_size=40,
        )
        low = result["mean_difference"]["ci_low"]
        high = result["mean_difference"]["ci_high"]
        covered += int(low <= true_difference <= high)
    coverage = covered / repetitions
    assert 0.88 <= coverage <= 0.99
