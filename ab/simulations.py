"""Симуляції помилки I роду, потужності та порівняння тестів."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ab.bootstrap import bootstrap_mean_test
from ab.config import (
    ALPHA, GROUP_A, GROUP_B, METHOD_EFFECT_ROUNDS, METHOD_SAMPLE_SIZES,
    N_BOOT_METHOD_COMPARISON, N_PRIMARY_METRICS, N_SIMULATIONS_METHOD_COMPARISON,
    N_SIMULATIONS_POWER, N_SIMULATIONS_TYPE1, POWER_RELATIVE_EFFECTS,
    POWER_SAMPLE_SIZES, SEED,
)


def _welch_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Welch p-value from sufficient statistics, for repeated simulation loops."""
    n_a, n_b = len(a), len(b)
    var_a, var_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se2 = var_a / n_a + var_b / n_b
    if se2 == 0:
        return 1.0 if float(np.mean(a)) == float(np.mean(b)) else 0.0
    df_denom = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = se2**2 / df_denom if df_denom > 0 else np.inf
    t_value = (float(np.mean(b)) - float(np.mean(a))) / np.sqrt(se2)
    return float(2 * stats.t.sf(abs(t_value), df=df))


def _z_pvalue(success_a: int, success_b: int, n_a: int, n_b: int) -> float:
    pooled = (success_a + success_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se == 0:
        return 1.0
    z = (success_b / n_b - success_a / n_a) / se
    return float(2 * stats.norm.sf(abs(z)))


def _rate_summary(rejections: np.ndarray, iterations: int) -> tuple[float, float]:
    rate = float(np.mean(rejections))
    return rate, float(np.sqrt(rate * (1 - rate) / iterations))


def simulate_type1_error(
    frame: pd.DataFrame,
    *,
    iterations: int = N_SIMULATIONS_TYPE1,
    alpha: float = ALPHA,
    seed: int = SEED + 101,
) -> dict[str, Any]:
    """Перевіряє FPR випадковим перемішуванням міток на pooled емпіричних рядках."""
    if iterations < 2_000:
        raise ValueError("Для оцінки помилки I роду потрібно щонайменше 2 000 реплік.")
    if not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")
    required = ["version", "sum_gamerounds", "retention_1", "retention_7"]
    if any(column not in frame for column in required):
        raise ValueError("У наборі відсутні поля для симуляції помилки I роду.")
    n_a = int((frame["version"] == GROUP_A).sum())
    n_b = int((frame["version"] == GROUP_B).sum())
    pooled = frame[["sum_gamerounds", "retention_1", "retention_7"]].to_numpy(dtype=float)
    if n_a < 2 or n_b < 2 or len(pooled) != n_a + n_b:
        raise ValueError("Неприпустимі розміри A/B груп для симуляції.")
    if not np.isfinite(pooled).all():
        raise ValueError("Симуляція не приймає пропуски чи нескінченності.")

    rng = np.random.default_rng(seed)
    p_values = np.empty((iterations, 3), dtype=float)
    for index in range(iterations):
        order = rng.permutation(len(pooled))
        sample_a, sample_b = pooled[order[:n_a]], pooled[order[n_a:]]
        p_values[index, 0] = _welch_pvalue(sample_a[:, 0], sample_b[:, 0])
        p_values[index, 1] = _z_pvalue(int(sample_a[:, 1].sum()), int(sample_b[:, 1].sum()), n_a, n_b)
        p_values[index, 2] = _z_pvalue(int(sample_a[:, 2].sum()), int(sample_b[:, 2].sum()), n_a, n_b)

    alpha_bonferroni = alpha / N_PRIMARY_METRICS
    rejected_raw = p_values < alpha
    rejected_adjusted = p_values < alpha_bonferroni
    metrics = ("sum_gamerounds", "retention_1", "retention_7")
    rows = []
    for column, metric in enumerate(metrics):
        fpr_raw, se_raw = _rate_summary(rejected_raw[:, column], iterations)
        fpr_adjusted, se_adjusted = _rate_summary(rejected_adjusted[:, column], iterations)
        rows.append({
            "metric": metric,
            "iterations": iterations,
            "n_a": n_a,
            "n_b": n_b,
            "alpha": alpha,
            "bonferroni_alpha": alpha_bonferroni,
            "fpr_raw": fpr_raw,
            "mc_se_fpr_raw": se_raw,
            "fpr_bonferroni": fpr_adjusted,
            "mc_se_fpr_bonferroni": se_adjusted,
        })
    fwer_raw, se_fwer_raw = _rate_summary(np.any(rejected_raw, axis=1), iterations)
    fwer_bonf, se_fwer_bonf = _rate_summary(np.any(rejected_adjusted, axis=1), iterations)
    return {
        "schema_version": 1,
        "method": "random-label permutation under pooled empirical H0",
        "iterations": iterations,
        "seed": int(seed),
        "alpha": float(alpha),
        "bonferroni_family_size": N_PRIMARY_METRICS,
        "bonferroni_alpha": float(alpha_bonferroni),
        "group_sizes": {GROUP_A: n_a, GROUP_B: n_b},
        "assumption": (
            "Under H0, pooled player outcome rows are exchangeable across the randomized labels; "
            "all three metric values are shuffled together to preserve within-player dependence."
        ),
        "metrics": rows,
        "familywise_error_rate_raw": fwer_raw,
        "mc_se_fwer_raw": se_fwer_raw,
        "familywise_error_rate_bonferroni": fwer_bonf,
        "mc_se_fwer_bonferroni": se_fwer_bonf,
    }


def simulate_power(
    frame: pd.DataFrame,
    *,
    iterations: int = N_SIMULATIONS_POWER,
    sample_sizes: tuple[int, ...] = POWER_SAMPLE_SIZES,
    relative_effects: tuple[float, ...] = POWER_RELATIVE_EFFECTS,
    alpha: float = ALPHA,
    seed: int = SEED + 202,
) -> dict[str, Any]:
    """Оцінює потужність Welch і Z-тестів для ефектів 1%, 3%, 5% і різних n."""
    if iterations < 100:
        raise ValueError("Для симуляції потужності потрібно щонайменше 100 реплік на сценарій.")
    if any(n < 30 for n in sample_sizes) or any(effect <= 0 for effect in relative_effects):
        raise ValueError("Розміри вибірки мають бути >=30, ефекти — додатними частками.")
    if not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")
    control = frame.loc[frame["version"] == GROUP_A]
    rounds = control["sum_gamerounds"].to_numpy(dtype=float)
    if len(rounds) < 30 or not np.isfinite(rounds).all():
        raise ValueError("Невалідні контрольні дані для power simulation.")
    baseline_round_mean = float(rounds.mean())
    baseline_retention = {
        metric: float(control[metric].mean()) for metric in ("retention_1", "retention_7")
    }
    rng_retention = np.random.default_rng(seed + 1)
    rows: list[dict[str, Any]] = []
    bonferroni_alpha = alpha / N_PRIMARY_METRICS
    effects = (0.0, *relative_effects)

    for n in sample_sizes:
        for relative_effect in effects:
            round_delta = baseline_round_mean * relative_effect
            paired_rng = np.random.default_rng([seed, n, int(relative_effect * 10_000), 7])
            raw_rej, bonf_rej = np.zeros(iterations, dtype=bool), np.zeros(iterations, dtype=bool)
            for index in range(iterations):
                a = paired_rng.choice(rounds, size=n, replace=True)
                b = paired_rng.choice(rounds, size=n, replace=True)
                integer_shift = int(np.floor(round_delta))
                fractional_shift = round_delta - integer_shift
                increments = integer_shift + paired_rng.binomial(1, fractional_shift, size=n)
                b = b + increments
                p_value = _welch_pvalue(a, b)
                raw_rej[index] = p_value < alpha
                bonf_rej[index] = p_value < bonferroni_alpha
            rate, mc_se = _rate_summary(raw_rej, iterations)
            adjusted_rate, adjusted_se = _rate_summary(bonf_rej, iterations)
            rows.append({
                "metric": "sum_gamerounds",
                "metric_type": "FPR" if relative_effect == 0 else "Power",
                "relative_effect": float(relative_effect),
                "effect_absolute_rounds": float(round_delta),
                "effect_unit": "relative change to gate_30 mean",
                "sample_size_per_group": int(n),
                "iterations": int(iterations),
                "alpha": float(alpha),
                "bonferroni_alpha": float(bonferroni_alpha),
                "rejection_rate_raw": rate,
                "mc_se_raw": mc_se,
                "rejection_rate_bonferroni": adjusted_rate,
                "mc_se_bonferroni": adjusted_se,
                "seed": int(seed),
            })

            for metric, baseline in baseline_retention.items():
                rate_b = min(baseline * (1 + relative_effect), 0.999)
                successes_a = rng_retention.binomial(n, baseline, size=iterations)
                successes_b = rng_retention.binomial(n, rate_b, size=iterations)
                pooled = (successes_a + successes_b) / (2 * n)
                se = np.sqrt(pooled * (1 - pooled) * (2 / n))
                difference = successes_b / n - successes_a / n
                with np.errstate(divide="ignore", invalid="ignore"):
                    z = np.where(se > 0, difference / se, 0.0)
                p_values = 2 * stats.norm.sf(np.abs(z))
                raw_rej, bonf_rej = p_values < alpha, p_values < bonferroni_alpha
                rate, mc_se = _rate_summary(raw_rej, iterations)
                adjusted_rate, adjusted_se = _rate_summary(bonf_rej, iterations)
                rows.append({
                    "metric": metric,
                    "metric_type": "FPR" if relative_effect == 0 else "Power",
                    "relative_effect": float(relative_effect),
                    "effect_absolute_proportion": float(rate_b - baseline),
                    "effect_unit": "relative change to gate_30 rate",
                    "sample_size_per_group": int(n),
                    "iterations": int(iterations),
                    "alpha": float(alpha),
                    "bonferroni_alpha": float(bonferroni_alpha),
                    "rejection_rate_raw": rate,
                    "mc_se_raw": mc_se,
                    "rejection_rate_bonferroni": adjusted_rate,
                    "mc_se_bonferroni": adjusted_se,
                    "seed": int(seed),
                })

    return {
        "schema_version": 1,
        "method": "empirical resampling for rounds; binomial sampling for retention",
        "seed": int(seed),
        "iterations_per_scenario": int(iterations),
        "sample_sizes_per_group": list(sample_sizes),
        "relative_effects": list(relative_effects),
        "baselines": {
            "rounds_mean_gate_30": baseline_round_mean,
            "retention_rates_gate_30": baseline_retention,
        },
        "effect_definition": (
            "For each metric, 1%, 3%, and 5% are relative increases over the gate_30 baseline; "
            "round effects use an integer shift plus Bernoulli fractional increment per player "
            "so simulated rounds stay integer-valued; binary outcomes use p_B = p_A * (1 + effect)."
        ),
        "rows": rows,
    }


def _lognormal_parameters(mean: float, standard_deviation: float) -> tuple[float, float]:
    sigma2 = np.log1p((standard_deviation / mean) ** 2)
    return float(np.log(mean) - sigma2 / 2), float(np.sqrt(sigma2))


def _draw_method_pair(
    rng: np.random.Generator,
    scenario: str,
    n: int,
    effect: float,
    control: np.ndarray,
    clean_control: np.ndarray,
    extreme: float,
    normal_parameters: tuple[float, float],
    lognormal_parameters: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    mean, standard_deviation = normal_parameters
    if scenario == "normal_moment_matched":
        a = rng.normal(mean, standard_deviation, size=n)
        b = rng.normal(mean, standard_deviation, size=n) + effect
    elif scenario == "lognormal_moment_matched":
        log_mean, log_sd = lognormal_parameters
        a = rng.lognormal(log_mean, log_sd, size=n)
        b = rng.lognormal(log_mean, log_sd, size=n) + effect
    elif scenario == "empirical_gate_30":
        a = rng.choice(control, size=n, replace=True)
        b = rng.choice(control, size=n, replace=True) + effect
    elif scenario == "one_extreme_per_group":
        a = np.append(rng.choice(clean_control, size=n - 1, replace=True), extreme)
        b = np.append(rng.choice(clean_control, size=n - 1, replace=True) + effect, extreme)
    else:
        raise ValueError(f"Невідомий симуляційний розподіл: {scenario}")
    return a, b


def compare_methods(
    frame: pd.DataFrame,
    *,
    iterations: int = N_SIMULATIONS_METHOD_COMPARISON,
    n_boot: int = N_BOOT_METHOD_COMPARISON,
    sample_sizes: tuple[int, ...] = METHOD_SAMPLE_SIZES,
    effects: tuple[float, ...] = METHOD_EFFECT_ROUNDS,
    alpha: float = ALPHA,
    seed: int = SEED + 303,
) -> dict[str, Any]:
    """Порівнює Welch і Bootstrap на тих самих вибірках для чотирьох форм/хвостів."""
    control = frame.loc[frame["version"] == GROUP_A, "sum_gamerounds"].to_numpy(dtype=float)
    if len(control) < 30 or not np.isfinite(control).all():
        raise ValueError("Невалідна контрольна група для порівняння методів.")
    maximum = float(control.max())
    clean = control[control < maximum]
    if len(clean) < 2:
        raise ValueError("Потрібні щонайменше два контрольні значення без максимуму.")
    mean, sd = float(control.mean()), float(control.std(ddof=1))
    lognormal_params = _lognormal_parameters(mean, sd)
    scenarios = (
        "normal_moment_matched",
        "lognormal_moment_matched",
        "empirical_gate_30",
        "one_extreme_per_group",
    )
    rows: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(scenarios):
        for n_index, n in enumerate(sample_sizes):
            for effect_index, effect in enumerate(effects):
                rng_data = np.random.default_rng([seed, scenario_index, n_index, effect_index, 0])
                rng_boot = np.random.default_rng([seed, scenario_index, n_index, effect_index, 1])
                reject_welch = np.zeros(iterations, dtype=bool)
                reject_bootstrap = np.zeros(iterations, dtype=bool)
                for iteration in range(iterations):
                    a, b = _draw_method_pair(
                        rng_data, scenario, int(n), float(effect), control, clean, maximum,
                        (mean, sd), lognormal_params,
                    )
                    p_welch = _welch_pvalue(a, b)
                    p_boot = bootstrap_mean_test(
                        a, b, n_boot=n_boot, rng=rng_boot,
                    )["p_value"]
                    reject_welch[iteration] = p_welch < alpha
                    reject_bootstrap[iteration] = p_boot < alpha
                rate_welch, se_welch = _rate_summary(reject_welch, iterations)
                rate_boot, se_boot = _rate_summary(reject_bootstrap, iterations)
                paired = reject_welch.astype(np.int8) - reject_bootstrap.astype(np.int8)
                paired_diff = float(paired.mean())
                paired_se = float(paired.std(ddof=1) / np.sqrt(iterations)) if iterations > 1 else 0.0
                common = {
                    "distribution": scenario,
                    "effect_rounds": float(effect),
                    "metric_type": "FPR" if effect == 0 else "Power",
                    "sample_size_per_group": int(n),
                    "iterations": int(iterations),
                    "n_boot": int(n_boot),
                    "alpha": float(alpha),
                    "seed": int(seed),
                    "paired_difference_welch_minus_bootstrap": paired_diff,
                    "paired_mc_se": paired_se,
                    "paired_ci_95_low": paired_diff - 1.96 * paired_se,
                    "paired_ci_95_high": paired_diff + 1.96 * paired_se,
                    "both_reject": int(np.sum(reject_welch & reject_bootstrap)),
                    "only_welch_rejects": int(np.sum(reject_welch & ~reject_bootstrap)),
                    "only_bootstrap_rejects": int(np.sum(~reject_welch & reject_bootstrap)),
                    "neither_rejects": int(np.sum(~reject_welch & ~reject_bootstrap)),
                }
                rows.extend([
                    {**common, "method": "Welch", "rejection_rate": rate_welch, "mc_se": se_welch},
                    {**common, "method": "Bootstrap", "rejection_rate": rate_boot, "mc_se": se_boot},
                ])
    return {
        "schema_version": 1,
        "method": "paired simulated samples; two-sided Welch t-test vs null-centered studentized Bootstrap",
        "seed": int(seed),
        "distributions": list(scenarios),
        "sample_sizes_per_group": list(sample_sizes),
        "effects_rounds": list(effects),
        "iterations_per_scenario": int(iterations),
        "bootstrap_replicates_per_test": int(n_boot),
        "distribution_notes": {
            "normal_moment_matched": "Synthetic symmetric benchmark matched to gate_30 mean and SD; may include negative values.",
            "lognormal_moment_matched": "Synthetic positive right-skewed benchmark matched to gate_30 mean and SD.",
            "empirical_gate_30": "Resampling with replacement from the observed gate_30 rounds, including its rare maximum.",
            "one_extreme_per_group": "Exactly one observed maximum is inserted in each group; the treatment shift is applied only to ordinary B observations.",
        },
        "rows": rows,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
    temporary.replace(path)


def _save_power_plot(power: dict[str, Any], output_dir: Path) -> Path:
    rows = power["rows"]
    metrics = ("sum_gamerounds", "retention_1", "retention_7")
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.8))
    for ax, metric in zip(axes, metrics):
        subset = [r for r in rows if r["metric"] == metric and r["relative_effect"] > 0]
        for effect in power["relative_effects"]:
            curve = sorted((r for r in subset if r["relative_effect"] == effect),
                           key=lambda row: row["sample_size_per_group"])
            ax.plot([r["sample_size_per_group"] for r in curve],
                    [r["rejection_rate_raw"] for r in curve], marker="o",
                    label=f"{effect:.0%} relative effect")
        ax.axhline(ALPHA, color="grey", linestyle="--", linewidth=1, label="α = 0.05")
        ax.set(title=metric, xlabel="Sample size per group", ylabel="Power (raw α)", ylim=(0, 1))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Криві статистичної потужності (сценарні ефекти)")
    fig.tight_layout()
    path = output_dir / "ab_power_curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _save_method_comparison_plot(comparison: dict[str, Any], output_dir: Path) -> Path:
    rows = comparison["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    scenarios = comparison["distributions"]
    for ax, metric_type in zip(axes, ("FPR", "Power")):
        for scenario in scenarios:
            for method in ("Welch", "Bootstrap"):
                subset = [r for r in rows if r["distribution"] == scenario
                          and r["metric_type"] == metric_type and r["method"] == method]
                if not subset:
                    continue
                subset = sorted(subset, key=lambda r: r["sample_size_per_group"])
                effects = {r["effect_rounds"] for r in subset}
                if metric_type == "FPR" and effects != {0.0}:
                    continue
                ax.plot([r["sample_size_per_group"] for r in subset],
                        [r["rejection_rate"] for r in subset], marker="o",
                        linestyle="-" if method == "Welch" else "--",
                        label=f"{scenario} / {method}")
        ax.axhline(ALPHA, color="black", linestyle=":", linewidth=1, label="α = 0.05")
        ax.set(title=f"{metric_type}: Welch vs Bootstrap", xlabel="n на групу",
               ylabel="Частка відхилень", ylim=(0, 1))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.suptitle("Порівняння тестів на тих самих симульованих вибірках")
    fig.tight_layout()
    path = output_dir / "ab_welch_bootstrap_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run_simulations(
    frame: pd.DataFrame,
    output_dir: str | Path,
    *,
    type1_iterations: int = N_SIMULATIONS_TYPE1,
    power_iterations: int = N_SIMULATIONS_POWER,
    method_iterations: int = N_SIMULATIONS_METHOD_COMPARISON,
    method_n_boot: int = N_BOOT_METHOD_COMPARISON,
    seed: int = SEED,
) -> dict[str, Any]:
    """Запускає всі симуляції та записує параметри/оцінки похибки Монте-Карло."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    type1 = simulate_type1_error(frame, iterations=type1_iterations, seed=seed + 101)
    power = simulate_power(frame, iterations=power_iterations, seed=seed + 202)
    comparison = compare_methods(frame, iterations=method_iterations, n_boot=method_n_boot,
                                 seed=seed + 303)
    plots = [
        _save_power_plot(power, output),
        _save_method_comparison_plot(comparison, output),
    ]
    elapsed = time.perf_counter() - started
    type1["generated_at_utc"] = power["generated_at_utc"] = comparison["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(output / "type1_error.json", type1)
    _write_json(output / "power.json", power)
    _write_json(output / "method_comparison.json", comparison)
    config = {
        "schema_version": 1,
        "seed_root": int(seed),
        "alpha": ALPHA,
        "bonferroni_family_size": N_PRIMARY_METRICS,
        "type1_error": {"iterations": type1_iterations, "seed": seed + 101, "method": type1["method"]},
        "power": {
            "iterations_per_scenario": power_iterations,
            "sample_sizes_per_group": list(POWER_SAMPLE_SIZES),
            "relative_effects": list(POWER_RELATIVE_EFFECTS),
            "seed": seed + 202,
        },
        "method_comparison": {
            "iterations_per_scenario": method_iterations,
            "bootstrap_replicates_per_test": method_n_boot,
            "sample_sizes_per_group": list(METHOD_SAMPLE_SIZES),
            "effects_rounds": list(METHOD_EFFECT_ROUNDS),
            "distributions": comparison["distributions"],
            "seed": seed + 303,
        },
        "runtime_seconds": float(elapsed),
        "plots": [path.name for path in plots],
        "interpretation_note": "Симуляції є сценарними оцінками методів, а не прогнозами бізнес-ефекту Cookie Cats.",
    }
    _write_json(output / "simulation_config.json", config)
    return {"type1_error": type1, "power": power, "method_comparison": comparison,
            "config": config, "plots": [path.name for path in plots]}
