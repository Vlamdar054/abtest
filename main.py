"""Головний запуск аналізу Cookie Cats A/B Test."""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from config import DATA_PATH, DB_PATH, RESULTS_DIR
from ab.data import load_csv, validate_dataset
from ab.run import run_analysis
from database.init_db import initialize_database
from database.query_runner import run_analysis_queries


def run_pipeline(data_path: str | Path = DATA_PATH, run_simulations: bool = False) -> pd.DataFrame:
    print("1/4 — Завантаження та перевірка даних")
    raw_df = load_csv(data_path)
    df, report = validate_dataset(raw_df)
    print(f"Рядків: {report['row_count']:,}; унікальних гравців: {report['unique_userids']:,}")
    print(f"Розподіл груп: {report['group_counts']}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n2/4 — Імпорт до SQLite та SQL-звіти")
    db_result = initialize_database(data_path, DB_PATH, raw_df=raw_df)
    print(f"База даних: {db_result['database_path']}")
    with closing(sqlite3.connect(DB_PATH)) as connection:
        sql_results = run_analysis_queries(connection)
    for query_name, query_result in sql_results.items():
        query_result.to_csv(RESULTS_DIR / f"sql_{query_name}.csv", index=False)

    print("\n3/4 — Статистичний аналіз, перевірка чутливості та графіки")
    analysis = run_analysis(data_path, RESULTS_DIR, simulations=run_simulations)
    display = pd.DataFrame(analysis["metrics"])[[
        "metric", "difference_b_minus_a", "p_value", "p_adjusted_bonferroni",
        "significant_after_bonferroni",
    ]]
    print(display.to_string(index=False))
    srm = analysis["diagnostics"]["sample_ratio_mismatch"]
    print(
        f"SRM (припущення 50/50, alpha={srm['alpha']:g}): "
        f"chi2={srm['chi2_statistic']:.3f}, p={srm['p_value']:.4g}; "
        "співвідношення треба підтвердити за дизайном експерименту."
    )
    print("\n4/4 — Готово. JSON, SQL-таблиці та графіки збережено у results/.")
    if run_simulations:
        print("Симуляції включені; їхні параметри та оцінки похибки записані в JSON.")
    return pd.DataFrame(analysis["metrics"])


def run_outlier_mode(data_path: str | Path = DATA_PATH, iterations: int | None = None) -> None:
    from src.outlier_simulations import (
        check_outlier_presence, run_outlier_simulation, save_outlier_results,
    )
    from config import N_SIMULATIONS_OUTLIER, OUTLIER_VALUE
    df, _ = validate_dataset(load_csv(data_path))
    info = check_outlier_presence(df, OUTLIER_VALUE)
    print(f"Значення {OUTLIER_VALUE}: {info['count']} запис(ів), групи: {info['groups']}")
    simulation_iterations = N_SIMULATIONS_OUTLIER if iterations is None else iterations
    res = run_outlier_simulation(df, iterations=simulation_iterations)
    for path in save_outlier_results(res):
        print("  -", path.name)
    print(res[["scenario", "metric_type", "rate_welch", "rate_bootstrap",
               "paired_diff_welch_minus_boot", "paired_mc_se"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Аналіз A/B-тесту Cookie Cats")
    parser.add_argument("--data", default=str(DATA_PATH), help="Шлях до cookie_cats.csv")
    simulation_modes = parser.add_mutually_exclusive_group()
    simulation_modes.add_argument(
        "--simulations", action="store_true",
        help="Додатково запустити A/A та Power симуляції (може тривати довше)",
    )
    simulation_modes.add_argument(
        "--outlier-sim", action="store_true",
        help="Окремий режим: дослідження впливу викиду (повільно)",
    )
    parser.add_argument("--iterations", type=int, default=None, help="Ітерацій для --outlier-sim")
    args = parser.parse_args()
    if args.iterations is not None and not args.outlier_sim:
        parser.error("--iterations можна використовувати лише разом із --outlier-sim.")
    if args.outlier_sim:
        run_outlier_mode(args.data, args.iterations)
        return
    run_pipeline(args.data, run_simulations=args.simulations)


if __name__ == "__main__":
    main()
