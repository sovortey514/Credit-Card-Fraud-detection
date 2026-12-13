"""Reproducible descriptive EDA of existing, provisional seed-11 pilots."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    base = Path("data/development/pilots_v2")
    out = Path("reports/r4_eda")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    datasets = {}
    for scenario in ("behavioral", "S0", "S1", "S2", "S3", "S4"):
        path = base / f"seed11_{scenario}"
        events = pd.read_parquet(path / "transactions.parquet")
        truth = pd.read_parquet(path / "ground_truth.parquet")
        data = events.merge(truth[["transaction_id", "is_fraud", "fraud_type"]], on="transaction_id", validate="one_to_one")
        assert len(data) == len(events) == len(truth)
        data["local_hour"] = pd.to_datetime(data.timestamp, utc=True).dt.tz_convert("Asia/Phnom_Penh").dt.hour
        data["day"] = (pd.to_datetime(data.timestamp, utc=True) - pd.Timestamp("2025-01-01T00:00:00Z")).dt.total_seconds() / 86400
        datasets[scenario] = data
        summary[scenario] = {"rows": len(data), "fraud": int(data.is_fraud.sum()),
            "missing_event_cells": int(events.isna().sum().sum()), "duplicate_ids": int(events.transaction_id.duplicated().sum()),
            "amount_usd_quantiles": {str(k): float(v) for k, v in data.amount_usd.quantile([.1,.5,.9,.99]).items()},
            "channels": data.channel.value_counts().to_dict(), "currencies": data.currency.value_counts().to_dict(),
            "categories": data.merchant_category.value_counts().to_dict(), "provinces": data.province.value_counts().to_dict(),
            "hour_counts": {str(k): int(v) for k, v in data.local_hour.value_counts().sort_index().items()},
            "fraud_types": data.fraud_type.value_counts().to_dict(),
            "monitoring_windows": [{"start": day, "rows": int(((data.day >= day) & (data.day < day+2)).sum()),
                "fraud": int(data.loc[(data.day >= day) & (data.day < day+2), "is_fraud"].sum())} for day in range(144, 180, 2)]}
    b = datasets["behavioral"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for flag, group in b.groupby("is_fraud"):
        axes[0,0].hist(np.log10(group.amount_usd), bins=65, density=True, histtype="step", label="Fraud" if flag else "Legitimate")
    axes[0,0].set(xlabel="log10 amount (USD equivalent)", ylabel="Density", title="Amount distributions"); axes[0,0].legend()
    pd.crosstab(b.channel, b.is_fraud, normalize="columns").plot.bar(ax=axes[0,1], rot=0)
    axes[0,1].set(title="Channel distribution by class", ylabel="Share within class"); axes[0,1].legend(["Legitimate", "Fraud"])
    pd.crosstab(b.local_hour, b.is_fraud, normalize="columns").plot(ax=axes[1,0])
    axes[1,0].set(title="Local-hour distribution", xlabel="Hour in Phnom Penh", ylabel="Share within class"); axes[1,0].legend(["Legitimate", "Fraud"])
    rates = b.groupby("fraud_type").size().drop("NONE", errors="ignore").sort_values()
    rates.plot.barh(ax=axes[1,1], color="#245b91"); axes[1,1].set(title="Behavioral fraud mechanisms", xlabel="Transactions")
    fig.suptitle("Seed 11 behavioral pilot: synthetic transactions", fontsize=14)
    fig.savefig(out / "behavioral_overview.png", dpi=250); fig.savefig(out / "behavioral_overview.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    names = ["S0", "S1", "S2", "S3", "S4"]
    for name in names:
        d = datasets[name]
        groups = pd.cut(d.day, bins=[0,144,158.4,180], right=False, labels=["0–144", "144–158.4", "158.4–180"])
        grouped = d.groupby(groups, observed=False)
        axes[0].plot([0,1,2], grouped.amount_usd.mean(), marker="o", label=name)
        axes[1].plot([0,1,2], grouped.is_fraud.mean()*100, marker="o", label=name)
    for ax, title, ylabel in zip(axes, ("Mean amount", "Observed fraud prevalence"), ("USD equivalent", "Fraud (%)")):
        ax.set(title=title, ylabel=ylabel, xticks=[0,1,2], xticklabels=["0–144", "144–158.4", "158.4–180"], xlabel="Simulation day")
    axes[1].legend(title="Scenario"); fig.suptitle("Controlled scenarios: diagnostic labels", fontsize=14)
    fig.savefig(out / "scenario_comparison.png", dpi=250); fig.savefig(out / "scenario_comparison.pdf"); plt.close(fig)
    (out / "seed11_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: {"rows": v["rows"], "fraud": v["fraud"], "missing_event_cells": v["missing_event_cells"]} for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
