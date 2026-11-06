"""Додаткові навчальні симуляції A/A та статистичної потужності.

Цей модуль не є обов'язковим для першого запуску курсового проєкту.
Параметри симуляції — сценарні припущення, а не фактичні властивості продукту.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    ALPHA, GROUP_ORDER, N_BOOT_SIM, N_SIMULATIONS, N_SIMULATIONS_BOOT,
    POWER_ROUND_EFFECTS, SEED, SIMULATION_SAMPLE_SIZE,
)
from src.bootstrap import bootstrap_mean_test


def run_aa_simulation(
    df: pd.DataFrame,
    iterations: int = N_SIMULATIONS,
    sample_size: int = SIMULATION_SAMPLE_SIZE,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> pd.DataFrame:
    """Оцінює частоту хибних спрацювань на однаковому об'єднаному розподілі.

    Для кожної метрики обидві групи генеруються з одного емпіричного
    об'єднаного розподілу з поверненням. Це навчальна A/A-симуляція.
    """
    if iterations < 100 or sample_size < 30:
        raise ValueError("Для симуляції задайте iterations >= 100 і sample_size >= 30.")

    rng = np.random.default_rng(seed)
    pooled = df[["sum_gamerounds", "retention_1", "retention_7"]].to_numpy(dtype=float)
    p_values: dict[str, list[float]] = {
        "Welch: sum_gamerounds": [],
        "Z-test: retention_1": [],
        "Z-test: retention_7": [],
    }

    for _ in range(iterations):
        # Беремо цілі рядки, а не кожну метрику окремо: так зберігаємо
        # емпіричні залежності між активністю та retention.
        sample_a = pooled[rng.integers(0, len(pooled), size=sample_size)]
        sample_b = pooled[rng.integers(0, len(pooled), size=sample_size)]
        p_values["Welch: sum_gamerounds"].append(
            float(stats.ttest_ind(sample_b[:, 0], sample_a[:, 0], equal_var=False).pvalue)
        )

        for column, metric_name in (
            (1, "Z-test: retention_1"),
            (2, "Z-test: retention_7"),
        ):
            values_a = sample_a[:, column]
            values_b = sample_b[:, column]
            successes_a = int(values_a.sum())
            successes_b = int(values_b.sum())
            rate_a = successes_a / sample_size
            rate_b = successes_b / sample_size
            pooled_rate = (successes_a + successes_b) / (2 * sample_size)
            standard_error = np.sqrt(
                pooled_rate * (1 - pooled_rate) * (2 / sample_size)
            )
            if standard_error == 0:
                p_value = 1.0
            else:
                z_value = (rate_b - rate_a) / standard_error
                p_value = float(2 * stats.norm.sf(abs(z_value)))
            p_values[metric_name].append(p_value)

    p_matrix = np.column_stack([np.asarray(values) for values in p_values.values()])
    bonferroni_alpha = alpha / p_matrix.shape[1]
    familywise_raw = float(np.mean(np.any(p_matrix < alpha, axis=1)))
    familywise_bonferroni = float(np.mean(np.any(p_matrix < bonferroni_alpha, axis=1)))

    rows = []
    for test_name, values in p_values.items():
        values_array = np.asarray(values)
        observed_fpr = float(np.mean(values_array < alpha))
        adjusted_fpr = float(np.mean(values_array < bonferroni_alpha))
        monte_carlo_se = float(np.sqrt(observed_fpr * (1 - observed_fpr) / iterations))
        rows.append({
            "test": test_name,
            "iterations": iterations,
            "sample_size_per_group": sample_size,
            "alpha": alpha,
            "bonferroni_alpha": bonferroni_alpha,
            "estimated_false_positive_rate": observed_fpr,
            "fpr_after_bonferroni": adjusted_fpr,
            "familywise_error_rate_raw": familywise_raw,
            "familywise_error_rate_bonferroni": familywise_bonferroni,
            "monte_carlo_se_raw_fpr": monte_carlo_se,
        })
    return pd.DataFrame(rows)


def estimate_power_scenarios(
    df: pd.DataFrame,
    round_effects: tuple[float, ...] = (0, 1, 3, 5, 10),
    retention_effects: tuple[float, ...] = (0, 0.005, 0.01, 0.02, 0.03),
    iterations: int = N_SIMULATIONS,
    sample_size: int = SIMULATION_SAMPLE_SIZE,
    alpha: float = ALPHA,
    seed: int = SEED + 1,
) -> pd.DataFrame:
    """Оцінює power для заданих штучних ефектів відносно групи gate_30.

    Для раундів до вибірки B додається задана кількість раундів.
    Для retention використовується p_B = min(p_A + delta, 0.999).
    Ці припущення треба явно описувати у звіті.
    """
    if iterations < 100 or sample_size < 30:
        raise ValueError("Для симуляції задайте iterations >= 100 і sample_size >= 30.")

    control = df.loc[df["version"] == GROUP_ORDER[0]]
    rounds_control = control["sum_gamerounds"].to_numpy(dtype=float)
    p_ret1 = float(control["retention_1"].mean())
    p_ret7 = float(control["retention_7"].mean())
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    bonferroni_alpha = alpha / 3

    for delta in round_effects:
        rejected_raw = 0
        rejected_adjusted = 0
        for _ in range(iterations):
            a = rng.choice(rounds_control, size=sample_size, replace=True)
            b = rng.choice(rounds_control, size=sample_size, replace=True) + delta
            p_value = stats.ttest_ind(b, a, equal_var=False).pvalue
            rejected_raw += int(p_value < alpha)
            rejected_adjusted += int(p_value < bonferroni_alpha)
        rows.append({
            "metric": "sum_gamerounds", "effect": delta,
            "effect_unit": "additional rounds",
            "power_raw_alpha": rejected_raw / iterations,
            "power_bonferroni_alpha": rejected_adjusted / iterations,
            "iterations": iterations,
        })

    for metric, base_rate in (("retention_1", p_ret1), ("retention_7", p_ret7)):
        for delta in retention_effects:
            p_b = min(base_rate + delta, 0.999)
            rejected_raw = 0
            rejected_adjusted = 0
            for _ in range(iterations):
                successes_a = int(rng.binomial(sample_size, base_rate))
                successes_b = int(rng.binomial(sample_size, p_b))
                pooled_rate = (successes_a + successes_b) / (2 * sample_size)
                se = np.sqrt(pooled_rate * (1 - pooled_rate) * (2 / sample_size))
                if se == 0:
                    p_value = 1.0
                else:
                    z = (successes_b / sample_size - successes_a / sample_size) / se
                    p_value = float(2 * stats.norm.sf(abs(z)))
                rejected_raw += int(p_value < alpha)
                rejected_adjusted += int(p_value < bonferroni_alpha)
            rows.append({
                "metric": metric, "effect": delta,
                "effect_unit": "absolute proportion (0.01 = 1 percentage point)",
                "power_raw_alpha": rejected_raw / iterations,
                "power_bonferroni_alpha": rejected_adjusted / iterations,
                "iterations": iterations,
            })

    return pd.DataFrame(rows)


def compare_welch_bootstrap(
    df: pd.DataFrame,
    effects: tuple[float, ...] = POWER_ROUND_EFFECTS,
    iterations: int = N_SIMULATIONS_BOOT,
    sample_size: int = SIMULATION_SAMPLE_SIZE,
    n_boot: int = N_BOOT_SIM,
    alpha: float = ALPHA,
    seed: int = SEED + 2,
) -> pd.DataFrame:
    """Порівнює Welch t-test і Bootstrap-тест на ТИХ САМИХ вибірках sum_gamerounds.

    A/A: обидві групи — з об'єднаного емпіричного розподілу (істина: H0) -> FPR.
    Power: група A — з gate_30, група B — з gate_30 + effect раундів (істина: H1) -> Power.
    Ефекти — сценарні припущення. Двосторонній рівень alpha для обох методів.
    """
    if iterations < 100 or sample_size < 30:
        raise ValueError("Для симуляції задайте iterations >= 100 і sample_size >= 30.")
    pooled = df["sum_gamerounds"].to_numpy(dtype=float)
    control = df.loc[df["version"] == GROUP_ORDER[0], "sum_gamerounds"].to_numpy(dtype=float)
    scenarios = [("A/A", 0.0, pooled)] + [("Power", float(e), control) for e in effects]

    rows: list[dict] = []
    for idx, (scenario, effect, source) in enumerate(scenarios):
        rng_data = np.random.default_rng([seed, idx, 0])   # вибірки
        rng_boot = np.random.default_rng([seed, idx, 1])   # Bootstrap-ресемпли
        reject_welch = reject_boot = 0
        for _ in range(iterations):
            a = rng_data.choice(source, size=sample_size, replace=True)
            b = rng_data.choice(source, size=sample_size, replace=True) + effect
            p_welch = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
            p_boot = bootstrap_mean_test(a, b, n_boot=n_boot, rng=rng_boot)["p_value"]
            reject_welch += p_welch < alpha
            reject_boot += p_boot < alpha
        for method, rejected in (("Welch", reject_welch), ("Bootstrap", reject_boot)):
            rate = rejected / iterations
            rows.append({
                "method": method, "scenario": scenario,
                "metric_type": "FPR" if effect == 0 else "Power",
                "effect_rounds": effect, "rejection_rate": rate,
                "monte_carlo_se": float(np.sqrt(rate * (1 - rate) / iterations)),
                "iterations": iterations, "sample_size_per_group": sample_size,
                "alpha": alpha, "n_boot": n_boot if method == "Bootstrap" else None,
                "seed": seed,
            })
    return pd.DataFrame(rows)
