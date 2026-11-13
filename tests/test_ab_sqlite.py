import sqlite3

import pandas as pd

from database.init_db import initialize_database
from database.query_runner import run_analysis_queries


def sample_frame():
    return pd.DataFrame({
        "userid": [1, 2, 3, 4],
        "version": ["gate_30", "gate_30", "gate_40", "gate_40"],
        "sum_gamerounds": [1, 9, 3, 11],
        "retention_1": [0, 1, 0, 1],
        "retention_7": [0, 0, 1, 1],
    })


def test_sqlite_import_is_repeatable_and_named_queries_run(tmp_path):
    database_path = tmp_path / "cookie_cats.db"
    frame = sample_frame()

    first = initialize_database(db_path=database_path, raw_df=frame)
    second = initialize_database(db_path=database_path, raw_df=frame)

    assert first["rows_imported"] == second["rows_imported"] == len(frame)
    with sqlite3.connect(database_path) as connection:
        row_count = connection.execute("SELECT COUNT(*) FROM player_logs").fetchone()[0]
        raw_count = connection.execute("SELECT COUNT(*) FROM player_logs_raw").fetchone()[0]
        results = run_analysis_queries(connection)

    assert row_count == raw_count == len(frame)
    assert set(results) == {"group_summary", "percentile_95", "top_players"}
    assert results["group_summary"]["players"].tolist() == [2, 2]
    assert results["percentile_95"]["percentile_95"].tolist() == [9, 11]
