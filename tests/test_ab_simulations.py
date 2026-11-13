import pandas as pd
import pytest

from ab.simulations import compare_methods, simulate_power, simulate_type1_error


def small_frame() -> pd.DataFrame:
    rows = []
    for index in range(120):
        group = "gate_30" if index < 60 else "gate_40"
        value = (index % 17) + 1
        rows.append({
            "userid": index,
            "version": group,
            "sum_gamerounds": value,
            "retention_1": int(index % 3 != 0),
            "retention_7": int(index % 5 == 0),
        })
    return pd.DataFrame(rows)


def test_power_zero_effect_rows_are_fpr_and_positive_effects_are_power():
    result = simulate_power(
        small_frame(), iterations=100, sample_sizes=(30,), relative_effects=(0.03,), seed=77,
    )
    rows = result["rows"]
    assert len(rows) == 6
    assert {row["metric_type"] for row in rows if row["relative_effect"] == 0} == {"FPR"}
    assert {row["metric_type"] for row in rows if row["relative_effect"] == 0.03} == {"Power"}
    assert all(row["iterations"] == 100 for row in rows)


def test_power_simulation_is_repeatable_for_a_fixed_seed():
    args = dict(iterations=100, sample_sizes=(30,), relative_effects=(0.01,), seed=81)
    assert simulate_power(small_frame(), **args) == simulate_power(small_frame(), **args)


def test_method_comparison_is_paired_and_labels_zero_effect_as_fpr():
    result = compare_methods(
        small_frame(), iterations=100, n_boot=100, sample_sizes=(30,), effects=(0.0, 1.0), seed=82,
    )
    assert len(result["rows"]) == 16
    for row in result["rows"]:
        assert row["metric_type"] == ("FPR" if row["effect_rounds"] == 0 else "Power")
        assert row["both_reject"] + row["only_welch_rejects"] + row["only_bootstrap_rejects"] + row["neither_rejects"] == 100


def test_type1_simulation_enforces_at_least_2000_permutations():
    with pytest.raises(ValueError, match="2 000"):
        simulate_type1_error(small_frame(), iterations=1999)
