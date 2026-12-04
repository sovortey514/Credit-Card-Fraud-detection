"""Generate a publication-ready benchmark chart from the frozen test report."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "final" / "metrics.csv"
OUTPUT_DIR = ROOT / "reports" / "figures"
OUTPUT_IMAGE = OUTPUT_DIR / "model_benchmark_performance.png"
OUTPUT_DATA = OUTPUT_DIR / "model_benchmark_performance.csv"

SELECTED = {
    "logistic_regression_borderline_smote_f1": "Logistic Regression\n(Borderline-SMOTE, F1)",
    "random_forest_f0": "Random Forest\n(F0)",
    "random_forest_smote_f1": "Random Forest\n(SMOTE, F1)",
    "xgboost_class_weight_f1": "XGBoost\n(Class-weight, F1)",
}


def main() -> None:
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        rows = {row["model"]: row for row in csv.DictReader(handle)}

    missing = set(SELECTED) - set(rows)
    if missing:
        raise RuntimeError(f"Missing benchmark rows in {SOURCE}: {sorted(missing)}")

    records = []
    for model_key, display_name in SELECTED.items():
        row = rows[model_key]
        records.append(
            {
                "model": display_name.replace("\n", " "),
                "source_model": model_key,
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1_score": float(row["f1"]),
                "pr_auc_ap": float(row["pr_auc_ap"]),
                "threshold": float(row["threshold"]),
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_DATA.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    metric_names = ["Precision", "Recall", "F1-score", "PR-AUC (AP)"]
    values = np.array(
        [[record["precision"], record["recall"], record["f1_score"], record["pr_auc_ap"]] for record in records]
    )
    colors = ["#1f5fbf", "#158f9d", "#3d78c8", "#0d6f78"]
    y = np.arange(len(records))
    bar_height = 0.18

    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for index, (metric_name, color) in enumerate(zip(metric_names, colors)):
        positions = y + (index - 1.5) * bar_height
        bars = ax.barh(positions, values[:, index], height=bar_height * 0.88, label=metric_name, color=color)
        for bar, value in zip(bars, values[:, index]):
            ax.text(
                min(value + 0.012, 0.965),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}",
                va="center",
                ha="left",
                fontsize=8.5,
                color="#102a43",
            )

    ax.set_yticks(y, [record["model"].replace(" ", " ") for record in records], fontsize=10, color="#102a43")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Score", fontsize=11, color="#102a43", labelpad=8)
    ax.set_title(
        "Frozen Test-Set Benchmark Performance Comparison",
        fontsize=18,
        fontweight="bold",
        color="#102a43",
        pad=18,
    )
    ax.grid(axis="x", color="#d9e2ec", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9fb3c8")
    ax.tick_params(axis="x", colors="#52606d")
    ax.legend(loc="lower right", frameon=False, ncol=2, fontsize=9)
    ax.text(
        0,
        -0.23,
        "Source: reports/final/metrics.csv | Credit Card Fraud Detection test split | 42,557 transactions | threshold calibrated on validation data",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#52606d",
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUTPUT_IMAGE, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT_IMAGE)


if __name__ == "__main__":
    main()
