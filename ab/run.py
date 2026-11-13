"""CLI для відтворюваного аналізу Cookie Cats A/B-тесту."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ab.bootstrap import (
    bootstrap_location_differences,
    bootstrap_mean_test,
    bootstrap_proportion_difference,
)
from ab.config import (
    ALPHA, DEFAULT_DATA_PATH, GROUP_A, GROUP_B, N_BOOT,
    N_PRIMARY_METRICS, RESULTS_DIR, SEED, BOOTSTRAP_BATCH_SIZE,
    SRM_ALPHA, SRM_EXPECTED_RATIO,
)
from ab.data import build_data_check_record, load_csv, validate_dataset
from ab.plots import save_analysis_plots, save_sensitivity_plot
from ab.sensitivity import exclude_above_quantile
from ab.simulations import run_simulations as execute_simulations
from ab.statistics import bonferroni_adjust, srm_test, student_ttest, two_proportion_ztest, welch_ttest

METRIC_INFO = {
    "sum_gamerounds": {"unit": "rounds", "description": "Кількість ігрових раундів на гравця."},
    "retention_1": {"unit": "proportion", "description": "Частка гравців, що повернулися на D1."},
    "retention_7": {"unit": "proportion", "description": "Частка гравців, що повернулися на D7."},
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _analyze_rounds(a: np.ndarray, b: np.ndarray, *, alpha: float, n_boot: int,
                    seed: int, batch_size: int) -> dict[str, Any]:
    adjusted_alpha = alpha / N_PRIMARY_METRICS
    welch = welch_ttest(a, b, alpha=alpha)
    welch_adjusted = welch_ttest(a, b, alpha=adjusted_alpha)
    student = student_ttest(a, b, alpha=alpha)
    bootstrap_ci = bootstrap_location_differences(
        a, b, n_boot=n_boot, confidence=1 - alpha,
        adjusted_confidence=1 - adjusted_alpha, seed=seed, batch_size=batch_size,
    )
    bootstrap_test = bootstrap_mean_test(a, b, n_boot=n_boot, seed=seed + 1,
                                         batch_size=batch_size)
    return {
        "metric": "sum_gamerounds",
        "unit": "rounds",
        "description": METRIC_INFO["sum_gamerounds"]["description"],
        "n_a": welch["n_a"],
        "n_b": welch["n_b"],
        "value_a": welch["mean_a"],
        "value_b": welch["mean_b"],
        "difference_b_minus_a": welch["difference_b_minus_a"],
        "primary_method": "Welch two-sample t-test",
        "test_statistic": welch["t_statistic"],
        "degrees_freedom": welch["degrees_freedom"],
        "p_value": welch["p_value"],
        "confidence_interval_95": {"low": welch["ci_low"], "high": welch["ci_high"]},
        "confidence_interval_bonferroni": {
            "level": welch_adjusted["ci_level"],
            "low": welch_adjusted["ci_low"],
            "high": welch_adjusted["ci_high"],
        },
        "student_t_test_secondary": student,
        "bootstrap_ci_95": bootstrap_ci["mean_difference"],
        "bootstrap_ci_median_95": bootstrap_ci["median_difference"],
        "bootstrap_test": bootstrap_test,
        "effect_sizes": {
            "cohen_d": welch["cohen_d"],
            "hedges_g": welch["hedges_g"],
        },
    }


def _analyze_retention(a: np.ndarray, b: np.ndarray, metric: str, *, alpha: float,
                       n_boot: int, seed: int) -> dict[str, Any]:
    adjusted_alpha = alpha / N_PRIMARY_METRICS
    z_result = two_proportion_ztest(a, b, alpha=alpha, adjusted_alpha=adjusted_alpha)
    # Допоміжне порівняння з Welch для бінарного результату — не основний тест.
    welch_secondary = welch_ttest(a.astype(float), b.astype(float), alpha=alpha)
    bootstrap_ci = bootstrap_proportion_difference(
        a, b, n_boot=n_boot, confidence=1 - alpha,
        adjusted_confidence=1 - adjusted_alpha, seed=seed,
    )
    return {
        "metric": metric,
        "unit": "proportion",
        "description": METRIC_INFO[metric]["description"],
        "n_a": z_result["n_a"],
        "n_b": z_result["n_b"],
        "value_a": z_result["rate_a"],
        "value_b": z_result["rate_b"],
        "difference_b_minus_a": z_result["difference_b_minus_a"],
        "primary_method": "Pooled two-proportion Z-test",
        "test_statistic": z_result["z_statistic"],
        "degrees_freedom": 1,
        "p_value": z_result["p_value"],
        "confidence_interval_95": {"low": z_result["ci_low"], "high": z_result["ci_high"]},
        "confidence_interval_bonferroni": {
            "level": z_result["adjusted_ci_level"],
            "low": z_result["adjusted_ci_low"],
            "high": z_result["adjusted_ci_high"],
        },
        "welch_t_test_secondary": {
            "p_value": welch_secondary["p_value"],
            "t_statistic": welch_secondary["t_statistic"],
            "note": "Допоміжне порівняння; для бінарної метрики основним є тест часток.",
        },
        "bootstrap_ci_95": bootstrap_ci,
        "effect_sizes": {"cohen_h": z_result["cohen_h"]},
    }


def _analyze_frame(frame, *, alpha: float, n_boot: int, seed: int,
                   batch_size: int, metric: str = "all") -> list[dict[str, Any]]:
    group_a = frame.loc[frame["version"] == GROUP_A]
    group_b = frame.loc[frame["version"] == GROUP_B]
    if group_a.empty or group_b.empty:
        raise ValueError("Обидві групи мають містити спостереження у кожному сценарії.")
    analyzed: list[dict[str, Any]] = []
    if metric in ("all", "sum_gamerounds"):
        analyzed.append(_analyze_rounds(
            group_a["sum_gamerounds"].to_numpy(), group_b["sum_gamerounds"].to_numpy(),
            alpha=alpha, n_boot=n_boot, seed=seed, batch_size=batch_size,
        ))
    if metric in ("all", "retention_1"):
        analyzed.append(_analyze_retention(
            group_a["retention_1"].to_numpy(), group_b["retention_1"].to_numpy(), "retention_1",
            alpha=alpha, n_boot=n_boot, seed=seed + 10,
        ))
    if metric in ("all", "retention_7"):
        analyzed.append(_analyze_retention(
            group_a["retention_7"].to_numpy(), group_b["retention_7"].to_numpy(), "retention_7",
            alpha=alpha, n_boot=n_boot, seed=seed + 20,
        ))
    correction = bonferroni_adjust(
        [row["p_value"] for row in analyzed], alpha=alpha, family_size=N_PRIMARY_METRICS,
    )
    for index, row in enumerate(analyzed):
        row["p_adjusted_bonferroni"] = correction["p_adjusted"][index]
        row["significant_after_bonferroni"] = row["p_adjusted_bonferroni"] < alpha
        row["alpha_adjusted_bonferroni"] = alpha / N_PRIMARY_METRICS
    return analyzed


def run_analysis(
    data_path: str | Path = DEFAULT_DATA_PATH,
    results_dir: str | Path = RESULTS_DIR,
    *,
    metric: str = "all",
    alpha: float = ALPHA,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    batch_size: int = BOOTSTRAP_BATCH_SIZE,
    simulations: bool = False,
) -> dict[str, Any]:
    """Запускає RAW аналіз і зберігає відтворювані JSON та графіки."""
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")
    if metric != "all" and metric not in METRIC_INFO:
        raise ValueError(f"Невідома метрика {metric!r}; оберіть {tuple(METRIC_INFO)} або all.")
    data_path, results_dir = Path(data_path).resolve(), Path(results_dir).resolve()
    raw_frame = load_csv(data_path)
    frame, data_report = validate_dataset(raw_frame)
    data_record = build_data_check_record(raw_frame, data_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    _write_json(results_dir / "data_check.json", data_record)

    group_a = frame.loc[frame["version"] == GROUP_A]
    group_b = frame.loc[frame["version"] == GROUP_B]
    srm = srm_test(
        int(len(group_a)), int(len(group_b)),
        expected_ratio=SRM_EXPECTED_RATIO, alpha=SRM_ALPHA,
    )
    analyzed = _analyze_frame(frame, alpha=alpha, n_boot=n_boot, seed=seed,
                              batch_size=batch_size, metric=metric)
    correction = bonferroni_adjust(
        [row["p_value"] for row in analyzed], alpha=alpha, family_size=N_PRIMARY_METRICS,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    analysis = {
        "schema_version": 1,
        "generated_at_utc": timestamp,
        "input": {"path": str(data_path), "sha256": _sha256(data_path)},
        "design": {
            "group_a": GROUP_A,
            "group_b": GROUP_B,
            "srm_expected_ratio_assumption": list(SRM_EXPECTED_RATIO),
            "effect_direction": "group_b - group_a",
            "n_a": int(len(group_a)),
            "n_b": int(len(group_b)),
            "primary_metrics": list(METRIC_INFO),
        },
        "parameters": {
            "alpha": float(alpha),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "batch_size": int(batch_size),
            "bootstrap_ci_method": "percentile",
            "bonferroni_family_size": N_PRIMARY_METRICS,
            "bonferroni_alpha": float(alpha / N_PRIMARY_METRICS),
        },
        "correction_check": correction,
        "diagnostics": {"sample_ratio_mismatch": srm},
        "metrics": analyzed,
    }
    metrics = {
        "schema_version": 1,
        "generated_at_utc": timestamp,
        "input": analysis["input"],
        "definitions": METRIC_INFO,
        "descriptive_by_group": data_report["descriptive_by_group"],
        "n_by_group": {GROUP_A: int(len(group_a)), GROUP_B: int(len(group_b))},
        "primary_direction": "gate_40 − gate_30",
    }
    _write_json(results_dir / "analysis.json", analysis)
    _write_json(results_dir / "metrics.json", metrics)
    plot_paths = save_analysis_plots(frame, analysis, results_dir)
    analysis["plots"] = [path.name for path in plot_paths]
    _write_json(results_dir / "analysis.json", analysis)

    # Sensitivity analysis is deliberately separate; RAW remains the estimate
    # used for the primary conclusion.
    sensitivity_frame, threshold = exclude_above_quantile(frame, quantile=0.999)
    sensitivity_metrics = _analyze_frame(
        sensitivity_frame,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed + 1000,
        batch_size=batch_size,
        metric=metric,
    )
    sensitivity_plot = save_sensitivity_plot(analyzed, sensitivity_metrics, results_dir)
    sensitivity = {
        "schema_version": 1,
        "generated_at_utc": timestamp,
        "input": analysis["input"],
        "scenario": "sensitivity_exclude_above_p99_9",
        "threshold": threshold,
        "parameters": {
            "alpha": float(alpha),
            "n_boot": int(n_boot),
            "seed": int(seed + 1000),
            "bonferroni_family_size": N_PRIMARY_METRICS,
        },
        "retention_caveat": (
            "Фільтр за кількістю раундів змінює склад когорти; sensitivity retention "
            "не є оцінкою початкової повної сукупності."
        ),
        "raw_metrics": analyzed,
        "sensitivity_metrics": sensitivity_metrics,
        "plot": sensitivity_plot.name,
    }
    _write_json(results_dir / "sensitivity.json", sensitivity)
    analysis["plots"].append(sensitivity_plot.name)
    if simulations:
        simulation_outputs = execute_simulations(frame, results_dir, seed=seed)
        analysis["simulation_outputs"] = [
            "type1_error.json", "power.json", "method_comparison.json", "simulation_config.json",
            *simulation_outputs["plots"],
        ]
        analysis["plots"].extend(simulation_outputs["plots"])
    _write_json(results_dir / "analysis.json", analysis)
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Аналіз A/B-тесту Cookie Cats")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Шлях до cookie_cats.csv")
    parser.add_argument("--results", default=str(RESULTS_DIR), help="Папка результатів")
    parser.add_argument("--metric", choices=("all", *METRIC_INFO), default="all")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=BOOTSTRAP_BATCH_SIZE)
    parser.add_argument("--simulations", action="store_true",
                        help="Додатково запустити type-I, power та порівняльні симуляції (до 15 хвилин)")
    args = parser.parse_args()
    result = run_analysis(args.data, args.results, metric=args.metric, alpha=args.alpha,
                          n_boot=args.n_boot, seed=args.seed, batch_size=args.batch_size,
                          simulations=args.simulations)
    print(f"Проаналізовано {result['design']['n_a'] + result['design']['n_b']:,} гравців.")
    print(f"JSON та графіки збережено: {Path(args.results).resolve()}")
    for row in result["metrics"]:
        print(f"{row['metric']}: difference_B_minus_A={row['difference_b_minus_a']:.6g}; "
              f"p={row['p_value']:.6g}; p_Bonferroni={row['p_adjusted_bonferroni']:.6g}")


if __name__ == "__main__":
    main()
