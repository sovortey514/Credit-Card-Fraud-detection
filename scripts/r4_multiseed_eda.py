"""Summarize five development seeds without combining their identities."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path("data/development/pilots_v2")
    output = Path("reports/r4_eda")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in (11, 22, 33, 44, 55):
        for scenario in ("behavioral", "S0", "S1", "S2", "S3", "S4"):
            folder = root / f"seed{seed}_{scenario}"
            events = pd.read_parquet(folder / "transactions.parquet")
            truth = pd.read_parquet(folder / "ground_truth.parquet")
            data = events.merge(truth[["transaction_id", "is_fraud", "fraud_type"]], on="transaction_id", validate="one_to_one")
            assert len(data) == len(events) == len(truth) == 100000
            local = pd.to_datetime(data.timestamp, utc=True).dt.tz_convert("Asia/Phnom_Penh")
            days = (pd.to_datetime(data.timestamp, utc=True) - pd.Timestamp("2025-01-01T00:00:00Z")).dt.total_seconds() / 86400
            rec = {"seed": seed, "scenario": scenario, "rows": len(data), "fraud": int(data.is_fraud.sum()),
                   "missing_event_cells": int(events.isna().sum().sum()), "duplicate_ids": int(events.transaction_id.duplicated().sum()),
                   "amount_usd_quantiles": {str(k): float(v) for k,v in data.amount_usd.quantile([.1,.5,.9,.99]).items()},
                   "channels": data.channel.value_counts().to_dict(), "currencies": data.currency.value_counts().to_dict(),
                   "merchant_categories": data.merchant_category.value_counts().to_dict(), "provinces": data.province.value_counts().to_dict(),
                   "hours": {str(k): int(v) for k,v in local.dt.hour.value_counts().sort_index().items()},
                   "fraud_types": data.fraud_type.value_counts().to_dict(),
                   "amount_by_class": {str(k): {str(q): float(v) for q,v in group.amount_usd.quantile([.1,.5,.9]).items()} for k,group in data.groupby("is_fraud")},
                   "monitoring": [{"start_day": d, "n": int(((days >= d) & (days < d+2)).sum()), "fraud": int(data.loc[(days >= d) & (days < d+2), "is_fraud"].sum())} for d in range(144,180,2)]}
            records.append(rec)
    (output / "multiseed_summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9,5), constrained_layout=True)
    for scenario in ("S0", "S1", "S2", "S3", "S4"):
        values = [100 * row["fraud"] / row["rows"] for row in records if row["scenario"] == scenario]
        ax.plot((11,22,33,44,55), values, marker="o", label=scenario)
    ax.set(xlabel="Development seed", ylabel="Fraud labels (%)", title="Controlled diagnostic scenarios across development seeds", xticks=(11,22,33,44,55))
    ax.legend(title="Scenario", ncol=5)
    fig.savefig(output / "multiseed_scenarios.png", dpi=250)
    fig.savefig(output / "multiseed_scenarios.pdf")
    plt.close(fig)
    print(json.dumps({"datasets": len(records), "events": sum(row["rows"] for row in records), "missing_event_cells": sum(row["missing_event_cells"] for row in records), "duplicate_ids": sum(row["duplicate_ids"] for row in records)}))


if __name__ == "__main__":
    main()
