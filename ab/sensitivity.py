"""Заздалегідь визначений аналіз чутливості до крайнього правого хвоста."""
from __future__ import annotations

import pandas as pd


def exclude_above_quantile(
    frame: pd.DataFrame,
    *,
    column: str = "sum_gamerounds",
    quantile: float = 0.999,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Повертає копію без значень понад pooled p99.9 і опис порогу.

    Вилучення є sensitivity-сценарієм, а не виправленням даних. Поріг
    розраховується на об'єднаній вибірці, однаковий для груп; RAW не змінюється.
    """
    if column not in frame.columns:
        raise ValueError(f"У даних немає колонки {column!r}.")
    if not 0 < quantile < 1:
        raise ValueError("quantile має бути між 0 та 1.")
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not values.notna().all():
        raise ValueError(f"Колонка {column} містить пропуски або нечислові значення.")
    cutoff = float(values.quantile(quantile, interpolation="linear"))
    keep = values.le(cutoff)
    filtered = frame.loc[keep].copy()
    excluded = frame.loc[~keep]
    by_group = {
        str(key): int(count)
        for key, count in excluded["version"].value_counts().sort_index().items()
    } if "version" in excluded.columns else {}
    return filtered, {
        "column": column,
        "quantile": float(quantile),
        "interpolation": "linear",
        "cutoff": cutoff,
        "rows_before": int(len(frame)),
        "rows_excluded": int((~keep).sum()),
        "rows_after": int(len(filtered)),
        "excluded_percent": float((~keep).mean() * 100) if len(frame) else 0.0,
        "excluded_by_group": by_group,
        "note": "Sensitivity-сценарій; основний аналіз використовує всі RAW-рядки.",
    }
