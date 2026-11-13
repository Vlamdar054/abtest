"""Завантаження, перевірка та аудит набору Cookie Cats."""
from __future__ import annotations

import hashlib
import platform
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import scipy

from ab.config import EXPECTED_COLUMNS, GROUP_ORDER, SEED, ZSCORE_THRESHOLD


class DataValidationError(ValueError):
    """CSV має помилки структури або значень, що не дозволяють аналіз."""


def load_csv(path: str | Path) -> pd.DataFrame:
    """Зчитує CSV; не видаляє, не підмінює та не виправляє рядки мовчки."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Не знайдено файл даних: {path}")
    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Не вдалося прочитати CSV {path}: {exc}") from exc


def _finite_number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def inspect_dataset(
    frame: pd.DataFrame,
    *,
    source_path: str | Path | None = None,
    expected_groups: tuple[str, ...] = GROUP_ORDER,
) -> dict[str, Any]:
    """Повертає машиночитаний аудит структури, якості та розподілів.

    Усі діагностики викидів описові: ця функція нічого не вилучає.
    """
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing_columns:
        return {
            "valid": False,
            "row_count": int(len(frame)),
            "column_count": int(len(frame.columns)),
            "columns": [str(column) for column in frame.columns],
            "missing_required_columns": missing_columns,
            "checks": {"required_columns_present": False},
        }

    data = frame.loc[:, EXPECTED_COLUMNS].copy()
    numeric_columns = ("userid", "sum_gamerounds", "retention_1", "retention_7")
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["version"] = data["version"].astype("string").str.strip()

    invalid_numeric = {
        column: int((data[column].isna() & frame[column].notna()).sum())
        for column in numeric_columns
    }
    missing_by_column = {column: int(data[column].isna().sum()) for column in EXPECTED_COLUMNS}
    duplicate_user_rows = int(data["userid"].duplicated(keep=False).sum())
    finite_mask = np.isfinite(data.loc[:, numeric_columns].to_numpy(dtype=float, na_value=np.nan))
    finite_values = bool(finite_mask.all())
    userid_integral = bool(data["userid"].dropna().mod(1).eq(0).all())
    rounds = data["sum_gamerounds"].dropna()
    rounds_integer = bool(rounds.mod(1).eq(0).all())
    rounds_nonnegative = bool(rounds.ge(0).all())
    retention_valid = {
        column: bool(data[column].dropna().isin((0, 1)).all())
        for column in ("retention_1", "retention_7")
    }
    observed_groups = sorted(data["version"].dropna().astype(str).unique().tolist())
    group_counts = {
        str(key): int(value)
        for key, value in data["version"].value_counts(dropna=False).sort_index().items()
    }
    groups_match = set(observed_groups) == set(expected_groups) and data["version"].notna().all()
    checks = {
        "required_columns_present": True,
        "no_missing_or_unparseable_values": sum(missing_by_column.values()) == 0,
        "userid_unique": duplicate_user_rows == 0,
        "numeric_values_finite": finite_values,
        "userid_is_integer": userid_integral,
        "rounds_are_nonnegative_integers": rounds_integer and rounds_nonnegative,
        "retention_is_binary": all(retention_valid.values()),
        "expected_groups_present": bool(groups_match),
    }

    by_group: dict[str, dict[str, Any]] = {}
    for group_name, group in data.groupby("version", dropna=False, sort=True):
        key = "<missing>" if pd.isna(group_name) else str(group_name)
        by_group[key] = {
            "n": int(len(group)),
            "rounds_mean": _finite_number(group["sum_gamerounds"].mean()),
            "rounds_median": _finite_number(group["sum_gamerounds"].median()),
            "rounds_std_sample": _finite_number(group["sum_gamerounds"].std(ddof=1)),
            "rounds_min": _finite_number(group["sum_gamerounds"].min()),
            "rounds_max": _finite_number(group["sum_gamerounds"].max()),
            "retention_1_rate": _finite_number(group["retention_1"].mean()),
            "retention_7_rate": _finite_number(group["retention_7"].mean()),
        }

    retention_joint_counts: dict[str, int] = {}
    retention_values = data[["retention_1", "retention_7"]]
    if (
        not retention_values.isna().any().any()
        and all(retention_values[column].isin((0, 1)).all() for column in retention_values)
    ):
        # pandas may infer binary CSV columns as bool; normalize before crosstab.
        retention_int = retention_values.astype("int8")
        joint = pd.crosstab(retention_int["retention_1"], retention_int["retention_7"])
        for d1 in (0, 1):
            for d7 in (0, 1):
                retention_joint_counts[f"retention_1={d1},retention_7={d7}"] = int(
                    joint.loc[d1, d7] if d1 in joint.index and d7 in joint.columns else 0
                )

    valid_rounds = data["sum_gamerounds"].dropna().astype(float)
    quantile_levels = (0.5, 0.9, 0.95, 0.99, 0.999)
    quantiles = {
        f"p{level * 100:g}": _finite_number(valid_rounds.quantile(level))
        for level in quantile_levels
    }
    if len(valid_rounds):
        q1 = float(valid_rounds.quantile(0.25))
        q3 = float(valid_rounds.quantile(0.75))
        iqr = q3 - q1
        iqr_upper = q3 + 1.5 * iqr
        mean = float(valid_rounds.mean())
        std = float(valid_rounds.std(ddof=1)) if len(valid_rounds) > 1 else 0.0
        zscore_count = int((np.abs((valid_rounds - mean) / std) > ZSCORE_THRESHOLD).sum()) if std else 0
        outlier_diagnostics = {
            "iqr_q1": q1,
            "iqr_q3": q3,
            "iqr": iqr,
            "iqr_upper_fence": iqr_upper,
            "count_above_iqr_upper_fence": int((valid_rounds > iqr_upper).sum()),
            "zscore_threshold": ZSCORE_THRESHOLD,
            "count_abs_zscore_above_threshold": zscore_count,
            "p99_9_cutoff": _finite_number(valid_rounds.quantile(0.999)),
            "note": "Діагностика не вилучає рядки; RAW залишається незмінним.",
        }
    else:
        outlier_diagnostics = {"note": "Немає валідних значень sum_gamerounds."}

    checks["valid"] = all(checks.values())
    return {
        "valid": checks["valid"],
        "source": str(Path(source_path).resolve()) if source_path is not None else None,
        "row_count": int(len(data)),
        "column_count": int(len(frame.columns)),
        "columns": [str(column) for column in frame.columns],
        "required_columns": list(EXPECTED_COLUMNS),
        "unique_userids": int(data["userid"].nunique(dropna=True)),
        "duplicate_user_rows": duplicate_user_rows,
        "missing_values_by_column": missing_by_column,
        "unparseable_numeric_by_column": invalid_numeric,
        "group_counts": group_counts,
        "expected_groups": list(expected_groups),
        "checks": checks,
        "descriptive_by_group": by_group,
        "retention_joint_counts": retention_joint_counts,
        "rounds_quantiles": quantiles,
        "outlier_diagnostics": outlier_diagnostics,
        "cleaning_policy": "Не імпутувати та не видаляти рядки мовчки; за помилки зупинити пайплайн.",
    }


def validate_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Валідує схему/значення й повертає типізовані дані та звіт аудиту."""
    report = inspect_dataset(frame)
    if not report["valid"]:
        failures = [name for name, passed in report["checks"].items() if not passed]
        raise DataValidationError(f"Набір даних не пройшов перевірку: {', '.join(failures)}")

    data = frame.loc[:, EXPECTED_COLUMNS].copy()
    data["userid"] = pd.to_numeric(data["userid"]).astype("int64")
    data["sum_gamerounds"] = pd.to_numeric(data["sum_gamerounds"]).astype("int64")
    data["retention_1"] = pd.to_numeric(data["retention_1"]).astype("int8")
    data["retention_7"] = pd.to_numeric(data["retention_7"]).astype("int8")
    data["version"] = data["version"].astype("string").str.strip().astype(str)
    return data, report


def build_data_check_record(frame: pd.DataFrame, source_path: str | Path) -> dict[str, Any]:
    """Формує повний JSON-звіт із хешем вхідного CSV та середовищем."""
    path = Path(source_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    report = inspect_dataset(frame, source_path=path)
    file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "schema_version": 1,
        "seed": SEED,
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "input_file": {
            "path": str(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": file_digest,
            "provenance": "Локальний датасет із наявної копії проєкту; початковий URL завантаження не задокументовано.",
        },
        "data": report,
    }
