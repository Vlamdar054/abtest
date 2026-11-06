"""Головний запуск аналізу Cookie Cats A/B Test."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import (
    ALPHA, DATA_PATH, DB_PATH, N_BOOT, N_SIMULATIONS, RESULTS_DIR, SEED,
    SIMULATION_SAMPLE_SIZE,
)
from database.init_db import initialize_database
from src.analysis import run_full_analysis
from src.data_preprocessing import describe_by_group, load_csv, validate_dataset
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
    saved_plots = save_eda_plots(df, RESULTS_DIR)

    print("\n4/5 — Статистичний аналіз RAW та IQR sensitivity")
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
        "Увага: RAW є основним аналізом; IQR — лише перевірка чутливості.",
        "Для retention у IQR-сценарії змінюється склад когорти, бо фільтр застосовано за sum_gamerounds.",
        "Bootstrap CI побудовано окремим ресемплінгом усередині груп A та B.",
        "Bonferroni застосовано до трьох основних p-values у кожному сценарії.",
    ]
    (RESULTS_DIR / "run_audit.txt").write_text("\n".join(audit), encoding="utf-8")

    print("\nОсновні результати RAW:")
    display_columns = [
        "metric", "value_a", "value_b", "difference_b_minus_a",
        "p_value", "bootstrap_p_value", "p_adjusted", "bootstrap_ci_low", "bootstrap_ci_high",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Аналіз A/B-тесту Cookie Cats")
    parser.add_argument("--data", default=str(DATA_PATH), help="Шлях до cookie_cats.csv")
    parser.add_argument(
        "--simulations", action="store_true",
        help="Додатково запустити A/A та Power симуляції (може тривати довше)",
    )
    args = parser.parse_args()
    run_pipeline(args.data, run_simulations=args.simulations)


if __name__ == "__main__":
    main()
