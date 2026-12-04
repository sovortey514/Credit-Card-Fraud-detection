"""Generate real ROC and precision-recall curves from the frozen test split."""

from __future__ import annotations

import csv
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "creditcard_test_features.parquet"
MODEL_DIR = ROOT / "models" / "creditcard"
OUTPUT_DIR = ROOT / "reports" / "figures"
OUTPUT = OUTPUT_DIR / "diagnostic_roc_pr_curves_real.png"
OUTPUT_DATA = OUTPUT_DIR / "diagnostic_roc_pr_curves_real.csv"

MODELS = {
    "logistic_regression_borderline_smote_f1": {
        "label": "Logistic Regression (Borderline-SMOTE, F1)",
        "color": "#6B7280",
    },
    "random_forest_f0": {
        "label": "Random Forest (F0)",
        "color": "#475569",
    },
    "random_forest_smote_f1": {
        "label": "Random Forest (SMOTE, F1) — highlighted",
        "color": "#0057B8",
    },
    "xgboost_class_weight_f1": {
        "label": "XGBoost (class-weight, F1)",
        "color": "#0F766E",
    },
}


def load_scores(frame: pd.DataFrame, model_key: str) -> tuple[pd.Series, object]:
    bundle = joblib.load(MODEL_DIR / f"{model_key}.joblib")
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    features = bundle["features"] if isinstance(bundle, dict) and "features" in bundle else None
    if not features:
        raise RuntimeError(f"No feature contract found in {model_key}")
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise RuntimeError(f"Missing features for {model_key}: {missing}")
    scores = model.predict_proba(frame[features])[:, 1]
    return pd.Series(scores), model


def main() -> None:
    frame = pd.read_parquet(DATA)
    y_true = frame["Class"].astype(int)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    curves: dict[str, dict[str, object]] = {}
    for model_key, metadata in MODELS.items():
        scores, _ = load_scores(frame, model_key)
        fpr, tpr, _ = roc_curve(y_true, scores)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        roc_auc = roc_auc_score(y_true, scores)
        average_precision = average_precision_score(y_true, scores)
        curves[model_key] = {
            "label": metadata["label"],
            "color": metadata["color"],
            "fpr": fpr,
            "tpr": tpr,
            "precision": precision,
            "recall": recall,
            "roc_auc": roc_auc,
            "average_precision": average_precision,
        }
        rows.append(
            {
                "model": model_key,
                "display_label": metadata["label"],
                "roc_auc": roc_auc,
                "average_precision": average_precision,
                "test_rows": len(y_true),
                "fraud_cases": int(y_true.sum()),
            }
        )

    with OUTPUT_DATA.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    highlighted = max(rows, key=lambda row: float(row["average_precision"]))["model"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), dpi=180)
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(color="#D9E2EC", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#829AB1")
        ax.spines["bottom"].set_color("#829AB1")

    for model_key, curve in curves.items():
        width = 3.0 if model_key == highlighted else 1.8
        alpha = 1.0 if model_key == highlighted else 0.85
        axes[0].plot(curve["fpr"], curve["tpr"], color=curve["color"], linewidth=width, alpha=alpha, label=f"{curve['label']} (AUC={curve['roc_auc']:.3f})")
        axes[1].plot(curve["recall"], curve["precision"], color=curve["color"], linewidth=width, alpha=alpha, label=f"{curve['label']} (AP={curve['average_precision']:.3f})")

    prevalence = float(y_true.mean())
    axes[0].plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.1, label="Random classifier")
    axes[1].axhline(prevalence, color="#94A3B8", linestyle="--", linewidth=1.1, label=f"Fraud prevalence ({prevalence:.3%})")
    axes[0].set_title("ROC Curves", fontsize=16, fontweight="bold", color="#071E3D")
    axes[0].set_xlabel("False Positive Rate (1 − Specificity)", color="#071E3D")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)", color="#071E3D")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[1].set_title("Precision–Recall Curves", fontsize=16, fontweight="bold", color="#071E3D")
    axes[1].set_xlabel("Recall (Sensitivity)", color="#071E3D")
    axes[1].set_ylabel("Precision", color="#071E3D")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    axes[1].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle("Imbalanced Credit-Card Fraud Detection: Diagnostic Curves", fontsize=20, fontweight="bold", color="#071E3D", y=1.02)
    fig.text(0.5, -0.02, f"Frozen chronological test split | {len(y_true):,} transactions | {int(y_true.sum())} fraud cases | highlighted: {highlighted}", ha="center", fontsize=8.5, color="#52606D")
    fig.tight_layout()
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
