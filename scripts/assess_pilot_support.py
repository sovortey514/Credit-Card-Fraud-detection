"""Read-only delayed-label and geography diagnostics for one saved pilot."""
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def assess(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        actual = hashlib.sha256((path / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Hash mismatch: {path / name}")
    events = pd.read_parquet(path / "transactions.parquet")
    truth = pd.read_parquet(path / "ground_truth.parquet")
    data = events.merge(truth, on="transaction_id", validate="one_to_one")
    origin = datetime(2025, 1, 1, tzinfo=timezone.utc)
    support = []
    for day in range(146, 181, 2):
        cutoff = origin + timedelta(days=day)
        eligible = (data.timestamp < cutoff) & (data.timestamp >= cutoff - timedelta(days=30)) & (data.label_available_at <= cutoff)
        earlier = eligible & (data.timestamp < cutoff - timedelta(days=15))
        later = eligible & ~earlier
        def counts(mask):
            pos = int(data.loc[mask, "is_fraud"].sum())
            return {"positive": pos, "negative": int(mask.sum()) - pos}
        total, first, second = counts(eligible), counts(earlier), counts(later)
        support.append({"day": day, "total": total, "calibration": first, "threshold": second,
            "meets_gate": total["positive"] >= 30 and total["negative"] >= 200 and all(x["positive"] >= 10 and x["negative"] >= 50 for x in (first, second))})
    history = data.sort_values(["timestamp", "transaction_id"], kind="stable").copy()
    previous = history.groupby("card_id", sort=False)[["timestamp", "channel", "latitude", "longitude"]].shift()
    elapsed = (history.timestamp - previous.timestamp).dt.total_seconds()
    lat1, lon1, lat2, lon2 = (np.radians(previous.latitude), np.radians(previous.longitude), np.radians(history.latitude), np.radians(history.longitude))
    haversine = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    distance = 12742 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    valid_speed = history.channel.isin(["POS", "ATM"]) & previous.channel.isin(["POS", "ATM"]) & (elapsed > 0)
    history["speed_from_previous_kmh"] = (distance * 3600 / elapsed).where(valid_speed)
    history["seconds_since_previous"] = elapsed
    physical = history.channel.isin(["POS", "ATM"])
    speed = history.speed_from_previous_kmh
    geo = {"legitimate_physical_over_200": int((physical & ~history.is_fraud & (speed > 200)).sum()),
           "geographical_fraud_physical_over_200": int((physical & (history.fraud_type == "GEO_ANOMALY") & (speed > 200)).sum()),
           "other_fraud_physical_over_200": int((physical & history.is_fraud & (history.fraud_type != "GEO_ANOMALY") & (speed > 200)).sum()),
           "online_observations": int((~physical).sum()), "physical_zero_time_ties": int((physical & (history.seconds_since_previous == 0)).sum()),
           "physical_cold_starts": int((physical & history.seconds_since_previous.isna()).sum())}
    novelty = ~history.duplicated(["card_id", "device_id"])
    overlap = {}
    for name, mask in (("legitimate", ~history.is_fraud), ("fraud", history.is_fraud)):
        part = history.loc[mask]
        overlap[name] = {"count": len(part), "amount_usd_q10_50_90": [float(x) for x in part.amount_usd.quantile([.1, .5, .9])],
                         "new_device_rate": float(novelty.loc[mask].mean()),
                         "ecommerce_rate": float((part.channel == "E_COMMERCE").mean()),
                         "physical_speed_over_200": int((physical & mask & (speed > 200)).sum())}
    return {"dataset": str(path), "hashes_valid": True, "size_bytes": sum(p.stat().st_size for p in path.iterdir() if p.is_file()),
            "label_support": support, "geography": geo, "behavioral_overlap": overlap}


if __name__ == "__main__":
    print(json.dumps(assess(sys.argv[1]), indent=2))
