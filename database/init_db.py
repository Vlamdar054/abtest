"""Створення SQLite БД та імпорт перевіреного CSV."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from config import DB_PATH, DATA_PATH, DATABASE_DIR
from ab.data import DataValidationError, load_csv, validate_dataset
from src.data_preprocessing import DatasetValidationError


def initialize_database(
    data_path: str | Path = DATA_PATH,
    db_path: str | Path = DB_PATH,
    raw_df: pd.DataFrame | None = None,
) -> dict[str, str | int | dict[str, int]]:
    """Створює staging/final таблиці та завантажує дані.

    Спочатку CSV повністю потрапляє до player_logs_raw. Після валідації
    рядки копіюються до player_logs із PRIMARY KEY та CHECK-обмеженнями.
    """
    if raw_df is None:
        raw_df = load_csv(data_path)

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:
        schema_path = DATABASE_DIR / "schema.sql"
        connection.executescript(schema_path.read_text(encoding="utf-8"))
        raw_df.to_sql("player_logs_raw", connection, if_exists="append", index=False)
        connection.commit()  # staging зберігається навіть у разі помилки валідації

        try:
            clean_df, report = validate_dataset(raw_df)
        except DataValidationError as exc:
            # Keep the public exception type used by the earlier database API.
            raise DatasetValidationError(str(exc)) from exc

        # Перед INSERT у фінальну таблицю дані вже пройшли перевірку.
        connection.executemany(
            """INSERT INTO player_logs
               (userid, version, sum_gamerounds, retention_1, retention_7)
               VALUES (?, ?, ?, ?, ?)""",
            clean_df.itertuples(index=False, name=None),
        )
        connection.commit()

    return {
        "database_path": str(db_path),
        "rows_imported": report["row_count"],
        "unique_users": report["unique_userids"],
        "versions": report["group_counts"],
    }


if __name__ == "__main__":
    result = initialize_database()
    print("SQLite успішно ініціалізовано:")
    for key, value in result.items():
        print(f"{key}: {value}")
