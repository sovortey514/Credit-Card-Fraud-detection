"""Generate a real threshold-calibration figure from the saved validation sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "models" / "creditcard_threshold_calibration_f1.json"
OUTPUT = ROOT / "reports" / "figures" / "threshold_calibration_real.png"
MODEL = "xgboost_class_weight_f1"


def main() -> None:
    report = json.loads(SOURCE.read_text(encoding="utf-8"))
    item = report["models"][MODEL]
    sweep = item["validation_sweep"]
    selected_threshold = float(item["selected_threshold"])
    target_recall = float(report["target_recall"])

    thresholds = [float(row["threshold"]) for row in sweep]
    recall = [float(row["recall"]) for row in sweep]
    false_alarms = [float(row["false_alarms_per_1000"]) for row in sweep]
    selected = min(sweep, key=lambda row: abs(float(row["threshold"]) - selected_threshold))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=180)
    fig.patch.set_facecolor("white")

    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(color="#d9e2ec", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#829ab1")
        ax.spines["bottom"].set_color("#829ab1")
        ax.tick_params(colors="#52606d")

    axes[0].plot(thresholds, recall, color="#0057B8", linewidth=3.2)
    axes[0].axhline(target_recall, color="#B42318", linestyle="--", linewidth=1.7, label="Target recall (85%)")
    axes[0].axvline(selected_threshold, color="#C00000", linestyle=":", linewidth=1.8)
    axes[0].scatter([selected_threshold], [float(selected["recall"])], color="#C00000", s=78, zorder=4)
    axes[0].set_title("Validation Recall by Threshold", fontsize=15, fontweight="bold", color="#071E3D")
    axes[0].set_xlabel("Decision threshold (τ)", color="#071E3D")
    axes[0].set_ylabel("Recall", color="#071E3D")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")

    axes[1].plot(thresholds, false_alarms, color="#007A7A", linewidth=3.2)
    axes[1].axvline(selected_threshold, color="#C00000", linestyle=":", linewidth=1.8)
    selected_fa = float(selected["false_alarms_per_1000"])
    axes[1].scatter([selected_threshold], [selected_fa], color="#C00000", s=78, zorder=4)
    axes[1].annotate(
        f"Selected τ* = {selected_threshold:.2f}\nRecall = {float(selected['recall']):.2f}\nFalse alarms = {selected_fa:.2f}/1,000",
        xy=(selected_threshold, selected_fa),
        xytext=(0.30, max(false_alarms) * 0.62),
        textcoords="data",
        arrowprops={"arrowstyle": "-|>", "color": "#C00000", "lw": 1.5},
        bbox={"boxstyle": "round,pad=0.45", "fc": "#FFF1F0", "ec": "#B42318", "lw": 1.2},
        fontsize=9,
        color="#8A1C1C",
    )
    axes[1].set_title("Validation False Alarms by Threshold", fontsize=15, fontweight="bold", color="#071E3D")
    axes[1].set_xlabel("Decision threshold (τ)", color="#071E3D")
    axes[1].set_ylabel("False alarms per 1,000 legitimate transactions", color="#071E3D")

    fig.suptitle(
        "Threshold Calibration for Credit-Card Fraud Detection",
        fontsize=19,
        fontweight="bold",
        color="#071E3D",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "XGBoost class-weight F1 | validation-only calibration | target recall ≥ 85% | source: creditcard_threshold_calibration_f1.json",
        ha="center",
        fontsize=8.5,
        color="#52606d",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
