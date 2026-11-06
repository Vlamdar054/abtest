"""Контрольоване дослідження впливу одного екстремального значення на Welch і Bootstrap.

Усі порівняння — на ТИХ САМИХ парах вибірок. Джерело вибірок — емпіричний розподіл
sum_gamerounds групи gate_30. Розмір кожної групи завжди sample_size: у групі з
примусовим викидом береться sample_size − 1 звичайних записів + рівно один викид.

Сценарії
  A  — природний важкий хвіст (джерело gate_30 як є) → FPR.
  B  — джерело без запису OUTLIER_VALUE → FPR.
  C  — по одному викиду в кожній групі (симетричний A/A) → FPR.
  D  — один викид лише в одній ВИПАДКОВО обраній групі (асиметричне забруднення);
       частка відхилень НЕ є номінальним FPR стандартного A/A.
  E  — ефекти POWER_ROUND_EFFECTS для структур B та C. Ефект додається до ЗВИЧАЙНИХ
       записів групи B; значення викиду лишається 49 854 (не зсувається).
Парна похибка: d_i = reject_welch_i − reject_bootstrap_i; SE = sd(d)/√N.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    ALPHA, GROUP_ORDER, N_BOOT_SIM, N_SIMULATIONS_OUTLIER, OUTLIER_VALUE,
    POWER_ROUND_EFFECTS, RESULTS_DIR, SEED, SIMULATION_SAMPLE_SIZE,
)
from src.bootstrap import bootstrap_mean_test


def check_outlier_presence(df: pd.DataFrame, value: int = OUTLIER_VALUE) -> dict[str, int | dict]:
    """Перевіряє, чи значення присутнє в даних, і в якій групі."""
    hit = df.loc[df["sum_gamerounds"] == value]
    if hit.empty:
        raise ValueError(f"Значення {value} відсутнє в sum_gamerounds; симуляцію не запущено.")
    return {"value": int(value), "count": int(len(hit)),
            "groups": hit["version"].value_counts().to_dict()}


def _scenario_plan(effects: tuple[float, ...]) -> list[tuple[str, str, float]]:
    plan = [("A", "natural", 0.0), ("B", "no_outlier", 0.0),
            ("C", "symmetric", 0.0), ("D", "asymmetric", 0.0)]
    for e in effects:
        plan += [(f"E_B_plus{e:g}", "no_outlier", float(e)), (f"E_C_plus{e:g}", "symmetric", float(e))]
    return plan


def _metric_type(structure: str, effect: float) -> str:
    if structure == "asymmetric":
        return "rejection_rate_asymmetric_contamination (NOT nominal FPR)"
    return "FPR" if effect == 0 else "Power"


def _draw_pair(rng, structure, effect, src_nat, src_clean, n, outlier):
    if structure == "natural":
        return rng.choice(src_nat, n), rng.choice(src_nat, n)
    if structure == "no_outlier":
        return rng.choice(src_clean, n), rng.choice(src_clean, n) + effect
    if structure == "symmetric":
        a = np.append(rng.choice(src_clean, n - 1), outlier)
        b = np.append(rng.choice(src_clean, n - 1) + effect, outlier)   # викид не зсувається
        return a, b
    if structure == "asymmetric":
        a, b = rng.choice(src_clean, n), rng.choice(src_clean, n)
        which = int(rng.integers(0, 2))
        if which == 0:
            a[-1] = outlier
        else:
            b[-1] = outlier
        return a, b
    raise ValueError(structure)


def run_outlier_simulation(
    df: pd.DataFrame,
    iterations: int = N_SIMULATIONS_OUTLIER,
    sample_size: int = SIMULATION_SAMPLE_SIZE,
    n_boot: int = N_BOOT_SIM,
    effects: tuple[float, ...] = POWER_ROUND_EFFECTS,
    alpha: float = ALPHA,
    seed: int = SEED + 7,
    outlier: int = OUTLIER_VALUE,
    scenarios: list[str] | None = None,
) -> pd.DataFrame:
    """Повертає по одному рядку на сценарій (обидва методи + парна статистика)."""
    if iterations < 100 or sample_size < 30:
        raise ValueError("Задайте iterations >= 100 і sample_size >= 30.")
    presence = check_outlier_presence(df, outlier)
    control = df.loc[df["version"] == GROUP_ORDER[0], "sum_gamerounds"].to_numpy(dtype=float)
    src_clean = control[control != outlier]
    rows = []
    for idx, (name, structure, effect) in enumerate(_scenario_plan(tuple(effects))):
        if scenarios and name not in scenarios:
            continue
        rng_data = np.random.default_rng([seed, idx, 0])
        rng_boot = np.random.default_rng([seed, idx, 1])
        rw = np.zeros(iterations, dtype=np.int8)
        rb = np.zeros(iterations, dtype=np.int8)
        for i in range(iterations):
            a, b = _draw_pair(rng_data, structure, effect, control, src_clean, sample_size, float(outlier))
            rw[i] = stats.ttest_ind(b, a, equal_var=False).pvalue < alpha
            rb[i] = bootstrap_mean_test(a, b, n_boot=n_boot, rng=rng_boot)["p_value"] < alpha
        d = rw.astype(int) - rb.astype(int)
        pw, pb = rw.mean(), rb.mean()
        paired_se = float(d.std(ddof=1) / np.sqrt(iterations))
        rows.append({
            "scenario": name, "structure": structure, "effect_rounds": effect,
            "metric_type": _metric_type(structure, effect),
            "rate_welch": float(pw), "mc_se_welch": float(np.sqrt(pw * (1 - pw) / iterations)),
            "rate_bootstrap": float(pb), "mc_se_bootstrap": float(np.sqrt(pb * (1 - pb) / iterations)),
            "paired_diff_welch_minus_boot": float(d.mean()), "paired_mc_se": paired_se,
            "paired_diff_ci_low": float(d.mean() - 1.96 * paired_se),
            "paired_diff_ci_high": float(d.mean() + 1.96 * paired_se),
            "both_reject": int(((rw == 1) & (rb == 1)).sum()),
            "only_welch_rejects": int(((rw == 1) & (rb == 0)).sum()),
            "only_bootstrap_rejects": int(((rw == 0) & (rb == 1)).sum()),
            "neither_rejects": int(((rw == 0) & (rb == 0)).sum()),
            "iterations": iterations, "sample_size_per_group": sample_size, "alpha": alpha,
            "n_boot": n_boot, "seed": seed, "outlier_value": outlier,
            "outlier_count_in_data": presence["count"], "outlier_groups_in_data": str(presence["groups"]),
        })
    return pd.DataFrame(rows)


def save_outlier_results(results: pd.DataFrame, out_dir: Path = RESULTS_DIR) -> list[Path]:
    """Окремий CSV для кожної групи сценаріїв: A, B, C, D, E."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key in ("A", "B", "C", "D", "E"):
        part = results[results["scenario"].str.split("_").str[0] == key]
        if not part.empty:
            path = out_dir / f"outlier_sim_{key}.csv"
            part.to_csv(path, index=False)
            paths.append(path)
    return paths
