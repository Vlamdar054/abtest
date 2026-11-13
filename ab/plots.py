"""Побудова локальних EDA та підсумкових графіків."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_analysis_plots(
    frame: pd.DataFrame,
    analysis: dict[str, Any],
    output_dir: str | Path,
) -> list[Path]:
    """Зберігає гістограму, retention та інтервали окремими читабельними осями."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    p99 = float(frame["sum_gamerounds"].quantile(0.99))
    fig, ax = plt.subplots(figsize=(9, 5))
    for version, group in frame.groupby("version", sort=True):
        ax.hist(group["sum_gamerounds"], bins=60, range=(0, max(p99, 1)),
                alpha=0.55, label=version)
    ax.set(title="Кількість ігрових раундів (відображення до P99)",
           xlabel="Кількість раундів", ylabel="Кількість гравців")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = output / "ab_rounds_histogram.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    rates = frame.groupby("version", sort=True)[["retention_1", "retention_7"]].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    rates.plot(kind="bar", ax=ax)
    ax.set(title="Retention за групами", xlabel="Група", ylabel="Гравці, %", ylim=(0, 100))
    ax.legend(["Retention 1 day", "Retention 7 days"])
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = output / "ab_retention_by_group.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    metric_rows = analysis["metrics"]
    figure, axes = plt.subplots(1, len(metric_rows), figsize=(5 * len(metric_rows), 4))
    if len(metric_rows) == 1:
        axes = [axes]
    for ax, row in zip(axes, metric_rows):
        estimate = float(row["difference_b_minus_a"])
        ci = row["bootstrap_ci_95"]
        scale = 100 if row["unit"] == "proportion" else 1
        label = "percentage points" if scale == 100 else "rounds"
        low, high = float(ci["ci_low"]) * scale, float(ci["ci_high"]) * scale
        point = estimate * scale
        ax.errorbar(point, 0, xerr=[[point - low], [high - point]], fmt="o", capsize=5)
        ax.axvline(0, color="grey", linestyle="--", linewidth=1)
        ax.set_title(row["metric"])
        ax.set_xlabel(f"Difference B − A, {label}")
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.2)
    figure.suptitle("Bootstrap 95% CI різниці gate_40 − gate_30")
    figure.tight_layout()
    path = output / "ab_bootstrap_confidence_intervals.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    saved.append(path)
    return saved
