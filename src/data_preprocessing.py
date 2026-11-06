"""Завантаження, перевірка та підготовка даних Cookie Cats."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import EXPECTED_COLUMNS, GROUP_ORDER, ZSCORE_THRESHOLD


class DatasetValidationError(ValueError):
    """Помилка, якщо CSV не відповідає очікуваній структурі."""


@dataclass(frozen=True)
class ValidationReport:
    rows: int
    unique_users: int
    missing_values: int
    duplicate_userids: int
    versions: dict[str, int]


def load_csv(path: str | Path) -> pd.DataFrame:
    """Зчитує CSV та перевіряє наявність потрібних колонок."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Не знайдено файл даних: {path}\n"
            "Завантажте cookie_cats.csv і покладіть його в папку data/."
        )

    df = pd.read_csv(path)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise DatasetValidationError(
            "У CSV відсутні обов'язкові колонки: " + ", ".join(missing_columns)
        )
    return df.loc[:, EXPECTED_COLUMNS].copy()


def validate_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Перевіряє дані та повертає типізований DataFrame.

    Навмисно не видаляє дублікати/аномальні значення автоматично: такі
    випадки мають бути помітними, а не непомітно змінювати вибірку.
    """
    data = df.loc[:, EXPECTED_COLUMNS].copy()

    for column in ("userid", "sum_gamerounds", "retention_1", "retention_7"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["version"] = data["version"].astype("string").str.strip()

    missing_values = int(data.isna().sum().sum())
    duplicate_userids = int(data["userid"].duplicated(keep=False).sum())

    if missing_values:
        details = data.isna().sum()
        details = details[details > 0].to_dict()
        raise DatasetValidationError(
            f"Знайдено пропущені або некоректні значення: {details}"
        )

    if duplicate_userids:
        raise DatasetValidationError(
            f"Знайдено {duplicate_userids} рядків із повторюваними userid. "
            "Перевірте джерело; автоматично видаляти їх небезпечно."
        )

    if not np.isfinite(data[["userid", "sum_gamerounds", "retention_1", "retention_7"]].to_numpy(dtype=float)).all():
        raise DatasetValidationError("У числових колонках є нескінченні значення.")

    if (data["userid"] % 1 != 0).any():
        raise DatasetValidationError("Колонка userid має містити цілі числа.")
    if (data["sum_gamerounds"] % 1 != 0).any() or (data["sum_gamerounds"] < 0).any():
        raise DatasetValidationError("sum_gamerounds має містити невід'ємні цілі числа.")

    for column in ("retention_1", "retention_7"):
        if not data[column].isin([0, 1]).all():
            raise DatasetValidationError(f"Колонка {column} має містити лише 0 або 1.")

    versions = set(data["version"].dropna().unique())
    if versions != set(GROUP_ORDER):
        raise DatasetValidationError(
            f"Очікувалися групи {GROUP_ORDER}, але у файлі знайдено {sorted(versions)}."
        )

    data["userid"] = data["userid"].astype("int64")
    data["sum_gamerounds"] = data["sum_gamerounds"].astype("int64")
    data["retention_1"] = data["retention_1"].astype("int8")
    data["retention_7"] = data["retention_7"].astype("int8")
    data["version"] = data["version"].astype(str)

    report = ValidationReport(
        rows=len(data),
        unique_users=int(data["userid"].nunique()),
        missing_values=missing_values,
        duplicate_userids=duplicate_userids,
        versions=data["version"].value_counts().sort_index().to_dict(),
    )
    return data, report


def split_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Повертає групи A (gate_30) та B (gate_40) у фіксованому порядку."""
    group_a = df.loc[df["version"] == GROUP_ORDER[0]].copy()
    group_b = df.loc[df["version"] == GROUP_ORDER[1]].copy()
    if group_a.empty or group_b.empty:
        raise DatasetValidationError("Одна з A/B-груп не містить спостережень.")
    return group_a, group_b


def make_iqr_sensitivity_sample(
    df: pd.DataFrame, multiplier: float = 1.5
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Формує додаткову вибірку без крайніх sum_gamerounds за правилом IQR.

    Це лише аналіз чутливості. Основним результатом лишається RAW-вибірка.
    Межі рахуються на об'єднаних A та B, щоб застосувати однаковий поріг.
    """
    q1 = float(df["sum_gamerounds"].quantile(0.25))
    q3 = float(df["sum_gamerounds"].quantile(0.75))
    iqr = q3 - q1
    lower = max(0.0, q1 - multiplier * iqr)
    upper = q3 + multiplier * iqr

    mask = df["sum_gamerounds"].between(lower, upper, inclusive="both")
    filtered = df.loc[mask].copy()
    removed = len(df) - len(filtered)
    summary: dict[str, float | int] = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "removed_rows": int(removed),
        "removed_percent": float(removed / len(df) * 100) if len(df) else 0.0,
    }
    return filtered, summary


def make_zscore_sensitivity_sample(
    df: pd.DataFrame, threshold: float = ZSCORE_THRESHOLD
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Sensitivity-вибірка без записів з |z| > threshold за sum_gamerounds.

    Середнє та std (ddof=1) рахуються на ОБ'ЄДНАНОМУ пулі A+B: однакове правило
    для обох груп, межі не залежать від групи (як і в IQR). Це не основний
    результат; RAW-вхід не змінюється (повертається копія).
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold має бути скінченним додатним числом.")
    values = df["sum_gamerounds"].to_numpy(dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    if std == 0:
        mask = np.ones(len(df), dtype=bool)  # нульова дисперсія: викидів немає
    else:
        mask = np.abs((values - mean) / std) <= threshold
    filtered = df.loc[mask].copy()
    removed = ~mask
    summary: dict[str, float | int] = {
        "zscore_mean": mean, "zscore_std": std, "zscore_threshold": float(threshold),
        "upper_bound": mean + threshold * std, "lower_bound": mean - threshold * std,
        "removed_rows": int(removed.sum()),
        "removed_percent": float(removed.mean() * 100) if len(df) else 0.0,
    }
    for version in GROUP_ORDER:
        in_group = (df["version"] == version).to_numpy()
        summary[f"removed_{version}"] = int((removed & in_group).sum())
    return filtered, summary


def describe_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Описова статистика для трьох основних метрик."""
    rows: list[dict[str, float | int | str]] = []
    for version, group in df.groupby("version", sort=True):
        rows.append({
            "version": version,
            "n": len(group),
            "rounds_mean": group["sum_gamerounds"].mean(),
            "rounds_median": group["sum_gamerounds"].median(),
            "rounds_std": group["sum_gamerounds"].std(ddof=1),
            "retention_1_rate": group["retention_1"].mean(),
            "retention_7_rate": group["retention_7"].mean(),
        })
    return pd.DataFrame(rows)
