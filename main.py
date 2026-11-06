"""Головний запуск аналізу Cookie Cats A/B Test."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import (
    ALPHA, DATA_PATH, DB_PATH, N_BOOT, N_SIMULATIONS, RESULTS_DIR, SEED,
    SIMULATION_SAMPLE_SIZE, SRM_ALPHA, SRM_EXPECTED_RATIO,
)
from database.init_db import initialize_database
from src.analysis import run_full_analysis
from src.data_preprocessing import describe_by_group, load_csv, validate_dataset
from src.stat_metrics import srm_test
from src.visualization import save_eda_plots, save_effect_plot


def run_pipeline(data_path: str | Path = DATA_PATH, run_simulations: bool = False) -> pd.DataFrame:
    print("1/5 — Завантаження та перевірка даних")
    raw_df = load_csv(data_path)
    df, report = validate_dataset(raw_df)
    print(f"Рядків: {report.rows:,}; унікальних гравців: {report.unique_users:,}")
    print(f"Розподіл груп: {report.versions}")

    print("\n2/5 — Імпорт до SQLite")
    db_result = initialize_database(data_path, DB_PATH)
    print(f"База даних: {db_result['database_path']}")

    print("\n3/5 — Описова статистика та EDA")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    description = describe_by_group(df)
    description.to_csv(RESULTS_DIR / "descriptive_statistics.csv", index=False)
    print(description.to_string(index=False))
    srm = srm_test(report.versions["gate_30"], report.versions["gate_40"], SRM_EXPECTED_RATIO, SRM_ALPHA)
    pd.DataFrame([srm]).to_csv(RESULTS_DIR / "srm_check.csv", index=False)
    print(f"SRM (очікування {SRM_EXPECTED_RATIO}): chi2={srm['chi2_statistic']:.3f}, "
          f"p={srm['p_value']:.4g}, SRM виявлено: {srm['srm_detected']} "
          "(діагностика; залежить від підтвердженого співвідношення).")
    saved_plots = save_eda_plots(df, RESULTS_DIR)

    print("\n4/5 — Статистичний аналіз RAW + IQR/Z-Score sensitivity")
    results, iqr_summary = run_full_analysis(df, n_boot=N_BOOT, alpha=ALPHA, seed=SEED)
    results.to_csv(RESULTS_DIR / "ab_test_results.csv", index=False)
    effect_plot = save_effect_plot(results, RESULTS_DIR)

    audit = [
        "COOKIE CATS A/B TEST — АУДИТ ЗАПУСКУ",
        f"Кількість рядків: {report.rows}",
        f"Кількість унікальних гравців: {report.unique_users}",
        f"Розподіл версій: {report.versions}",
        f"IQR lower fence: {iqr_summary['lower_fence']:.4f}",
        f"IQR upper fence: {iqr_summary['upper_fence']:.4f}",
        f"Вилучено у sensitivity-вибірці: {iqr_summary['removed_rows']} ({iqr_summary['removed_percent']:.2f}%)",
        f"Z-Score: |z|>{iqr_summary['z_zscore_threshold']}, межі {iqr_summary['z_lower_bound']:.2f}..{iqr_summary['z_upper_bound']:.2f}, "
        f"вилучено {iqr_summary['z_removed_rows']} (gate_30: {iqr_summary['z_removed_gate_30']}, gate_40: {iqr_summary['z_removed_gate_40']}).",
        f"SRM: p={srm['p_value']:.4g}, виявлено={srm['srm_detected']} (очікування {SRM_EXPECTED_RATIO}).",
        "Увага: RAW є основним аналізом; IQR — лише перевірка чутливості.",
        "Для retention у IQR-сценарії змінюється склад когорти, бо фільтр застосовано за sum_gamerounds.",
        "Bootstrap CI побудовано окремим ресемплінгом усередині груп A та B.",
        "Bonferroni застосовано до трьох основних p-values у кожному сценарії.",
    ]
    (RESULTS_DIR / "run_audit.txt").write_text("\n".join(audit), encoding="utf-8")

    print("\nОсновні результати RAW:")
    display_columns = [
        "metric", "value_a", "value_b", "difference_b_minus_a",
        "p_value", "student_p_value", "bootstrap_p_value", "p_adjusted", "bootstrap_ci_low", "bootstrap_ci_high",
        "significant_after_bonferroni",
    ]
    print(results.loc[results["scenario"] == "RAW", display_columns].to_string(index=False))

    if run_simulations:
        print("\n5/5 — A/A та Power симуляції")
        from src.simulations import (
            compare_welch_bootstrap, estimate_power_scenarios, run_aa_simulation,
        )
        aa = run_aa_simulation(df, iterations=N_SIMULATIONS, sample_size=SIMULATION_SAMPLE_SIZE)
        power = estimate_power_scenarios(df, iterations=N_SIMULATIONS, sample_size=SIMULATION_SAMPLE_SIZE)
        comparison = compare_welch_bootstrap(df)
        comparison.to_csv(RESULTS_DIR / "welch_vs_bootstrap_simulation.csv", index=False)
        aa.to_csv(RESULTS_DIR / "aa_simulation.csv", index=False)
        power.to_csv(RESULTS_DIR / "power_simulation.csv", index=False)
        print(aa.to_string(index=False))
        print(power.to_string(index=False))
        print(comparison.to_string(index=False))
    else:
        print("\n5/5 — Симуляції пропущено. Для запуску додайте параметр --simulations.")

    print("\nГотово. Результати та графіки збережено в папці results/.")
    for path in saved_plots + [effect_plot]:
        print(f"  - {path.name}")
    return results


def run_outlier_mode(data_path: str | Path = DATA_PATH, iterations: int | None = None) -> None:
    from src.outlier_simulations import (
        check_outlier_presence, run_outlier_simulation, save_outlier_results,
    )
    from config import N_SIMULATIONS_OUTLIER, OUTLIER_VALUE
    df, _ = validate_dataset(load_csv(data_path))
    info = check_outlier_presence(df, OUTLIER_VALUE)
    print(f"Значення {OUTLIER_VALUE}: {info['count']} запис(ів), групи: {info['groups']}")
    res = run_outlier_simulation(df, iterations=iterations or N_SIMULATIONS_OUTLIER)
    for path in save_outlier_results(res):
        print("  -", path.name)
    print(res[["scenario", "metric_type", "rate_welch", "rate_bootstrap",
               "paired_diff_welch_minus_boot", "paired_mc_se"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Аналіз A/B-тесту Cookie Cats")
    parser.add_argument("--data", default=str(DATA_PATH), help="Шлях до cookie_cats.csv")
    parser.add_argument(
        "--simulations", action="store_true",
        help="Додатково запустити A/A та Power симуляції (може тривати довше)",
    )
    parser.add_argument("--outlier-sim", action="store_true",
                        help="Окремий режим: дослідження впливу викиду (повільно)")
    parser.add_argument("--iterations", type=int, default=None, help="Ітерацій для --outlier-sim")
    args = parser.parse_args()
    if args.outlier_sim:
        run_outlier_mode(args.data, args.iterations)
        return
    run_pipeline(args.data, run_simulations=args.simulations)


if __name__ == "__main__":
    main()
