"""Графіки для EDA та підсумків статистичного аналізу."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_eda_plots(df: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Гістограма обрізана лише по осі X для читабельності; дані не видаляються.
    upper_view = float(df["sum_gamerounds"].quantile(0.99))
    fig, ax = plt.subplots(figsize=(9, 5))
    for version, group in df.groupby("version"):
        ax.hist(
            group["sum_gamerounds"], bins=60, range=(0, max(1, upper_view)),
            alpha=0.55, label=version,
        )
    ax.set_title("Розподіл кількості ігрових раундів (діапазон до 99-го перцентиля)")
    ax.set_xlabel("Кількість раундів")
    ax.set_ylabel("Кількість гравців")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = output_dir / "gamerounds_histogram.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    retention = df.groupby("version")[["retention_1", "retention_7"]].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    retention.plot(kind="bar", ax=ax)
    ax.set_title("Утримання гравців за версіями")
    ax.set_xlabel("Версія")
    ax.set_ylabel("Гравці, що повернулися (%)")
    ax.set_ylim(0, 100)
    ax.legend(["Retention 1 day", "Retention 7 days"])
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = output_dir / "retention_by_group.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)
    return saved


def save_effect_plot(results: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    raw = results.loc[results["scenario"] == "RAW"].copy()
    labels = ["Раунди", "Retention 1", "Retention 7"]
    raw = raw.set_index("metric").reindex(["sum_gamerounds", "retention_1", "retention_7"])

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(raw))
    estimates = raw["difference_b_minus_a"].astype(float).to_numpy()
    low = raw["bootstrap_ci_low"].astype(float).to_numpy()
    high = raw["bootstrap_ci_high"].astype(float).to_numpy()
    lower_error = estimates - low
    upper_error = high - estimates
    ax.errorbar(estimates, y, xerr=np.vstack([lower_error, upper_error]), fmt="o", capsize=4)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("Різниця між gate_40 та gate_30 з Bootstrap CI")
    ax.set_xlabel("Різниця B − A (частки для retention; раунди для sum_gamerounds)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    path = output_dir / "bootstrap_confidence_intervals.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
