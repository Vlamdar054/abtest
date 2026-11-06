"""Повний статистичний аналіз RAW та IQR-вибірок."""
from __future__ import annotations

import pandas as pd

from config import ALPHA, GROUP_ORDER, N_BOOT, SEED, BOOTSTRAP_BATCH_SIZE
from src.bootstrap import (
    bootstrap_mean_difference, bootstrap_mean_test, bootstrap_proportion_difference,
)
from src.data_preprocessing import (
    make_iqr_sensitivity_sample, make_zscore_sensitivity_sample, split_groups,
)
from src.stat_metrics import (
    bonferroni_adjust,
    chi_square_2x2,
    levene_test,
    student_ttest,
    two_proportion_ztest,
    welch_ttest,
)


def _analyze_one_scenario(
    df: pd.DataFrame,
    scenario: str,
    n_boot: int = N_BOOT,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> list[dict]:
    group_a, group_b = split_groups(df)
    results: list[dict] = []

    # 1. Кількість раундів: Welch — параметричний тест; Bootstrap — CI.
    welch = welch_ttest(
        group_a["sum_gamerounds"].to_numpy(),
        group_b["sum_gamerounds"].to_numpy(),
        alpha=alpha,
    )
    student = student_ttest(
        group_a["sum_gamerounds"].to_numpy(),
        group_b["sum_gamerounds"].to_numpy(),
        alpha=alpha,
    )
    levene = levene_test(
        group_a["sum_gamerounds"].to_numpy(), group_b["sum_gamerounds"].to_numpy(), alpha=alpha
    )
    boot_rounds = bootstrap_mean_difference(
        group_a["sum_gamerounds"].to_numpy(),
        group_b["sum_gamerounds"].to_numpy(),
        n_boot=n_boot,
        confidence=1 - alpha,
        seed=seed,
        batch_size=BOOTSTRAP_BATCH_SIZE,
    )
    boot_test = bootstrap_mean_test(
        group_a["sum_gamerounds"].to_numpy(),
        group_b["sum_gamerounds"].to_numpy(),
        n_boot=n_boot,
        seed=seed + 3,
        batch_size=BOOTSTRAP_BATCH_SIZE,
    )
    results.append({
        "scenario": scenario,
        "metric": "sum_gamerounds",
        "n_a": welch["n_a"], "n_b": welch["n_b"],
        "value_a": welch["mean_a"], "value_b": welch["mean_b"],
        "difference_b_minus_a": welch["difference"],
        "effect_size_name": "Cohen's d",
        "effect_size": welch["cohen_d"],
        "primary_test": "Welch t-test",
        "test_statistic": welch["t_statistic"],
        "degrees_freedom": welch["degrees_freedom"],
        "p_value": welch["p_value"],
        "welch_ci_low": welch["ci_low"],
        "welch_ci_high": welch["ci_high"],
        "bootstrap_ci_low": boot_rounds["ci_low"],
        "bootstrap_ci_high": boot_rounds["ci_high"],
        "bootstrap_se": boot_rounds["bootstrap_se"],
        "chi2_p_value": None,
        "bootstrap_p_value": boot_test["p_value"],
        "student_p_value": student["p_value"],
        "student_t_statistic": student["t_statistic"],
        "student_ci_low": student["ci_low"], "student_ci_high": student["ci_high"],
        "levene_p_value": levene["p_value"],
        "equal_variance_rejected": levene["unequal_variances"],
    })

    # 2–3. Retention: pooled two-proportion Z-test + Bootstrap CI + χ² audit.
    for offset, metric in enumerate(("retention_1", "retention_7"), start=1):
        values_a = group_a[metric].to_numpy()
        values_b = group_b[metric].to_numpy()
        z_result = two_proportion_ztest(values_a, values_b)
        boot_result = bootstrap_proportion_difference(
            values_a,
            values_b,
            n_boot=n_boot,
            confidence=1 - alpha,
            seed=seed + offset,
        )
        chi_result = chi_square_2x2(values_a, values_b)
        results.append({
            "scenario": scenario,
            "metric": metric,
            "n_a": z_result["n_a"], "n_b": z_result["n_b"],
            "value_a": z_result["rate_a"], "value_b": z_result["rate_b"],
            "difference_b_minus_a": z_result["difference"],
            "effect_size_name": "Cohen's h",
            "effect_size": z_result["cohen_h"],
            "primary_test": "Two-proportion Z-test",
            "test_statistic": z_result["z_statistic"],
            "degrees_freedom": 1,
            "p_value": z_result["p_value"],
            "welch_ci_low": None,
            "welch_ci_high": None,
            "bootstrap_ci_low": boot_result["ci_low"],
            "bootstrap_ci_high": boot_result["ci_high"],
            "bootstrap_se": boot_result["bootstrap_se"],
            "chi2_p_value": chi_result["p_value"],
            "bootstrap_p_value": None,
            "student_p_value": None, "student_t_statistic": None,
            "student_ci_low": None, "student_ci_high": None,
            "levene_p_value": None, "equal_variance_rejected": None,
        })

    # Bonferroni застосовується до трьох наперед визначених основних метрик.
    correction = bonferroni_adjust([row["p_value"] for row in results], alpha=alpha)
    for row, adjusted_p in zip(results, correction["adjusted_p_values"]):
        row["ci_level"] = 1 - alpha  # звичайні (нескориговані) довірчі інтервали
        # Bootstrap p-value (лише sum_gamerounds) — паралельна оцінка, основний p-value лишається Welch/Z.
        boot_p = row["bootstrap_p_value"]
        row["p_adjusted_bootstrap"] = None if boot_p is None else min(boot_p * len(results), 1.0)
        row["significant_bootstrap_after_bonferroni"] = (
            None if boot_p is None else bool(row["p_adjusted_bootstrap"] < alpha)
        )
        row["p_adjusted"] = adjusted_p
        row["alpha_adjusted"] = correction["alpha_adjusted"]
        row["significant_after_bonferroni"] = adjusted_p < alpha
        row["group_a"] = GROUP_ORDER[0]
        row["group_b"] = GROUP_ORDER[1]

    return results


def run_full_analysis(
    df: pd.DataFrame,
    n_boot: int = N_BOOT,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict]:
    """Порівнює RAW (основний) та sensitivity-вибірки IQR і Z-Score."""
    raw_results = _analyze_one_scenario(df, "RAW", n_boot, alpha, seed)
    iqr_df, iqr_summary = make_iqr_sensitivity_sample(df)

    if iqr_df["version"].nunique() != 2:
        raise ValueError("Після IQR-фільтрації одна з груп зникла; перевірте дані.")

    iqr_results = _analyze_one_scenario(iqr_df, "IQR_sensitivity", n_boot, alpha, seed + 100)

    z_df, z_summary = make_zscore_sensitivity_sample(df)
    if z_df["version"].nunique() != 2:
        raise ValueError("Після Z-Score-фільтрації одна з груп зникла; перевірте дані.")
    z_results = _analyze_one_scenario(z_df, "ZScore_sensitivity", n_boot, alpha, seed + 200)

    results = pd.DataFrame(raw_results + iqr_results + z_results)
    return results, {**iqr_summary, **{f"z_{k}": v for k, v in z_summary.items()}}
