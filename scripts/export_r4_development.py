"""Write a versioned, development-only, leakage-separated feature export."""
import hashlib
import json
import pickle
import time
import argparse
from pathlib import Path

import pandas as pd
from src.fraud_detection.synthetic_features import FEATURES, PARTITIONS, prepare_development_fold
from scripts.validate_r4_pilot import peak_working_set


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(11, 22, 33, 44, 55), default=11)
    parser.add_argument("--scenario", choices=("behavioral", "S0", "S1", "S2", "S3", "S4"), default="S0")
    args = parser.parse_args()
    started = time.perf_counter()
    mode = "behavioral" if args.scenario == "behavioral" else "controlled_diagnostic"
    source = Path(f"data/development/pilots_v2/seed{args.seed}_{args.scenario}")
    destination = Path(f"data/development/r4_features/v1/seed{args.seed}/{mode}/{args.scenario}")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["seed"], manifest["config"]["scenario"], manifest["generation_mode"]) != (args.seed, args.scenario, mode):
        raise ValueError("Unexpected source identity")
    source_hashes = {name: digest(source / name) for name in ("transactions.parquet", "ground_truth.parquet")}
    if any(source_hashes[name] != manifest["sha256"][name] for name in source_hashes):
        raise ValueError("Source manifest hash mismatch")
    evidence = json.loads(Path("data/development/pilots_v2/seed11_r4_process_validation.json").read_text())
    if not all(evidence[x] for x in ("fresh_process_restart_equal", "final_state_equal", "s0_s2_features_equal")):
        raise ValueError("R4 parity evidence did not pass")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    events = pd.read_parquet(source / "transactions.parquet")
    truth = pd.read_parquet(source / "ground_truth.parquet")
    result = prepare_development_fold(events, truth)
    destination.mkdir(parents=True)
    files = {}
    splits = {}
    for name, lo, hi in PARTITIONS:
        part = result["partitions"][name]
        features = result["features"].loc[part.index].copy()
        assert list(features) == list(FEATURES)
        features.to_parquet(destination / f"{name}_features.parquet", index=False)
        pd.testing.assert_frame_equal(features.reset_index(drop=True), pd.read_parquet(destination / f"{name}_features.parquet"), check_exact=True)
        # Mapping is separate from model features, permitting joins without feeding IDs to models.
        pd.DataFrame({"transaction_id": part.transaction_id.to_numpy(), "timestamp": part.timestamp.to_numpy()}).to_parquet(destination / f"{name}_index.parquet", index=False)
        if name != "evaluation":
            result["eligible"][name][["transaction_id", "is_fraud", "label_available_at"]].to_parquet(destination / f"{name}_eligible_labels.parquet", index=False)
        splits[name] = {"start_day_inclusive": lo, "end_day_exclusive": hi, "rows": len(part),
                        "eligible_labels": len(result["eligible"][name]) if name != "evaluation" else None,
                        "eligible_positive": int(result["eligible"][name].is_fraud.sum()) if name != "evaluation" else None}
    with (destination / "train_preprocessor.pkl").open("wb") as f:
        pickle.dump(result["preprocessor"], f, protocol=pickle.HIGHEST_PROTOCOL)
    for path in destination.iterdir():
        files[path.name] = digest(path)
    output = {"version": "r4-development-features-v1", "seed": args.seed, "scenario": args.scenario, "generation_mode": mode,
        "source_sha256": source_hashes, "source_manifest_sha256": digest(source / "manifest.json"),
        "features": list(FEATURES), "feature_dtypes": {k: str(v) for k,v in result["features"].dtypes.items()},
        "splits": splits, "files_sha256": files,
        "preprocessing": {"fitting_rows": "eligible day [0,90) labels available by day 108", "numeric": "median imputation and standard scaling", "categorical": "most-frequent imputation and one-hot encoding with unknowns ignored", "pickle_trusted_sources_only": True},
        "leakage_audit": {"separate_feature_and_identifier_tables": True, "evaluation_labels_exported": False, "seed11_reference_parity_evidence": evidence},
        "runtime_seconds": time.perf_counter()-started, "peak_working_set_bytes": peak_working_set(),
        "limitations": ["Development-only; methodology and supervisor approval pending", "Labels in non-evaluation partitions are available only at specified fitting cutoffs"]}
    (destination / "manifest.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"destination": str(destination), "splits": splits}, indent=2))


if __name__ == "__main__":
    main()
