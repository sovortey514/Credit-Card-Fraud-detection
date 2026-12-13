"""Independently check persisted development export manifest, splits and labels."""
import json
import argparse
from datetime import timedelta
from pathlib import Path
import pandas as pd
from scripts.export_r4_development import digest
from src.fraud_detection.synthetic_features import FEATURES, PARTITIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(11, 22, 33, 44, 55), default=11)
    parser.add_argument("--scenario", choices=("behavioral", "S0", "S1", "S2", "S3", "S4"), default="S0")
    args = parser.parse_args()
    mode = "behavioral" if args.scenario == "behavioral" else "controlled_diagnostic"
    root = Path(f"data/development/r4_features/v1/seed{args.seed}/{mode}/{args.scenario}")
    manifest = json.loads((root / "manifest.json").read_text())
    assert (manifest["seed"], manifest["scenario"], manifest["generation_mode"]) == (args.seed, args.scenario, mode)
    assert manifest["features"] == list(FEATURES)
    for name, expected in manifest["files_sha256"].items():
        assert digest(root / name) == expected, name
    source = Path(f"data/development/pilots_v2/seed{args.seed}_{args.scenario}")
    for name, expected in manifest["source_sha256"].items():
        assert digest(source / name) == expected, name
    expected_events = pd.read_parquet(source / "transactions.parquet")
    source_truth = pd.read_parquet(source / "ground_truth.parquet").set_index("transaction_id")
    origin = pd.Timestamp("2025-01-01T00:00:00Z")
    cutoffs = {"train": 108, "selection": 108, "calibration": 126, "policy": 144}
    all_ids = []
    for name, lo, hi in PARTITIONS:
        features = pd.read_parquet(root / f"{name}_features.parquet")
        index = pd.read_parquet(root / f"{name}_index.parquet")
        assert list(features.columns) == list(FEATURES)
        assert {k: str(v) for k, v in features.dtypes.items()} == manifest["feature_dtypes"]
        assert len(features) == len(index) == manifest["splits"][name]["rows"]
        ts = pd.to_datetime(index.timestamp, utc=True)
        assert ((ts >= origin + timedelta(days=lo)) & (ts < origin + timedelta(days=hi))).all()
        all_ids.extend(index.transaction_id.tolist())
        if name != "evaluation":
            labels = pd.read_parquet(root / f"{name}_eligible_labels.parquet")
            eligible_truth = source_truth.loc[index.transaction_id]
            expected_ids = set(eligible_truth.index[pd.to_datetime(eligible_truth.label_available_at, utc=True) <= origin + timedelta(days=cutoffs[name])])
            assert set(labels.transaction_id) == expected_ids
            actual = labels.set_index("transaction_id")
            assert actual.is_fraud.equals(source_truth.loc[actual.index, "is_fraud"])
        else:
            assert not (root / "evaluation_eligible_labels.parquet").exists()
    assert len(all_ids) == len(set(all_ids)) == len(expected_events)
    assert set(all_ids) == set(expected_events.transaction_id)
    print("PASS: feature schema, persisted hashes, source hashes, disjoint coverage, boundaries and eligible label membership/values")


if __name__ == "__main__":
    main()
