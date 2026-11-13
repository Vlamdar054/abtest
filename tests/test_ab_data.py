import numpy as np
import pandas as pd
import pytest

from ab.data import DataValidationError, inspect_dataset, validate_dataset


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "userid": [1, 2, 3, 4],
        "version": ["gate_30", "gate_30", "gate_40", "gate_40"],
        "sum_gamerounds": [0, 10, 3, 11],
        "retention_1": [0, 1, 0, 1],
        "retention_7": [0, 0, 1, 1],
    })


def test_valid_dataset_is_typed_and_not_modified():
    frame = valid_frame()
    validated, report = validate_dataset(frame)
    assert report["valid"]
    assert report["row_count"] == 4
    assert report["unique_userids"] == 4
    assert report["group_counts"] == {"gate_30": 2, "gate_40": 2}
    assert validated["userid"].dtype == np.dtype("int64")
    assert frame["userid"].dtype == np.dtype("int64")


def test_retention_joint_counts_do_not_assume_a_funnel():
    report = inspect_dataset(valid_frame())
    assert report["retention_joint_counts"] == {
        "retention_1=0,retention_7=0": 1,
        "retention_1=0,retention_7=1": 1,
        "retention_1=1,retention_7=0": 1,
        "retention_1=1,retention_7=1": 1,
    }


def test_boolean_retention_columns_are_normalized_before_counting():
    frame = valid_frame()
    frame["retention_1"] = frame["retention_1"].astype(bool)
    frame["retention_7"] = frame["retention_7"].astype(bool)
    report = inspect_dataset(frame)
    assert report["retention_joint_counts"]["retention_1=0,retention_7=1"] == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda df: df.assign(userid=[1, 1, 3, 4]),
        lambda df: df.assign(retention_1=[0, np.nan, 0, 1]),
        lambda df: df.assign(sum_gamerounds=[0, -1, 3, 11]),
        lambda df: df.assign(retention_7=[0, 0, 2, 1]),
        lambda df: df.assign(version=["gate_30", "gate_30", "gate_40", "unknown"]),
        lambda df: df.assign(userid=[1, "invalid", 3, 4]),
    ],
)
def test_invalid_data_fails_without_silent_cleaning(mutate):
    frame = mutate(valid_frame())
    report = inspect_dataset(frame)
    assert not report["valid"]
    with pytest.raises(DataValidationError):
        validate_dataset(frame)


def test_missing_required_column_is_reported():
    frame = valid_frame().drop(columns="retention_7")
    assert inspect_dataset(frame)["missing_required_columns"] == ["retention_7"]
    with pytest.raises(DataValidationError):
        validate_dataset(frame)
