import pandas as pd
import pytest

from src.data_preprocessing import DatasetValidationError, validate_dataset


def valid_frame():
    return pd.DataFrame({
        "userid": [1, 2, 3, 4],
        "version": ["gate_30", "gate_30", "gate_40", "gate_40"],
        "sum_gamerounds": [10, 20, 15, 25],
        "retention_1": [0, 1, 1, 0],
        "retention_7": [0, 0, 1, 0],
    })


def test_validation_accepts_valid_data():
    clean, report = validate_dataset(valid_frame())
    assert len(clean) == 4
    assert report.unique_users == 4
    assert report.versions == {"gate_30": 2, "gate_40": 2}


def test_validation_rejects_duplicate_userids():
    df = valid_frame()
    df.loc[3, "userid"] = 3
    with pytest.raises(DatasetValidationError, match="повторюваними userid"):
        validate_dataset(df)


def test_validation_rejects_invalid_retention_value():
    df = valid_frame()
    df.loc[0, "retention_1"] = 2
    with pytest.raises(DatasetValidationError, match="лише 0 або 1"):
        validate_dataset(df)


def test_database_keeps_staging_rows_when_validation_fails(tmp_path):
    import sqlite3
    from database.init_db import initialize_database

    df = valid_frame()
    df.loc[3, "userid"] = 3  # duplicate id must not enter the validated table
    csv_path = tmp_path / "bad.csv"
    db_path = tmp_path / "test.db"
    df.to_csv(csv_path, index=False)

    with pytest.raises(DatasetValidationError):
        initialize_database(csv_path, db_path)

    with sqlite3.connect(db_path) as connection:
        raw_count = connection.execute("SELECT COUNT(*) FROM player_logs_raw").fetchone()[0]
        final_count = connection.execute("SELECT COUNT(*) FROM player_logs").fetchone()[0]
    assert raw_count == 4
    assert final_count == 0
