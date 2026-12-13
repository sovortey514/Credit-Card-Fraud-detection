"""Independent development-stream parity and fresh-process restart validation."""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from src.fraud_detection.synthetic_features import CausalFeatureStream, FEATURES
from scripts.validate_r4_pilot import peak_working_set


def worker(mode, work):
    source = Path("data/development/pilots_v2") / ("seed11_S2" if mode == "s2" else "seed11_S0") / "transactions.parquet"
    events = pd.read_parquet(source).sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)
    midpoint = len(events) // 2
    if mode == "resume":
        with (work / "checkpoint.pkl").open("rb") as f:
            stream = CausalFeatureStream.restore(pickle.load(f))
        subset = events.iloc[midpoint:]
    else:
        stream = CausalFeatureStream()
        subset = events.iloc[:midpoint] if mode == "first" else events
    rows = [stream.process(row) for row in subset.to_dict("records")]
    output = pd.DataFrame(rows, columns=FEATURES)
    output.insert(0, "transaction_id", subset.transaction_id.to_numpy())
    output.to_parquet(work / f"{mode}.parquet", index=False)
    with (work / ("checkpoint.pkl" if mode == "first" else f"{mode}_state.pkl")).open("wb") as f:
        pickle.dump(stream.checkpoint(), f, protocol=pickle.HIGHEST_PROTOCOL)
    (work / f"{mode}.json").write_text(json.dumps({"pid": os.getpid(), "rows": len(output), "peak_working_set_bytes": peak_working_set()}))


def main():
    if len(sys.argv) > 1:
        worker(sys.argv[1], Path(sys.argv[2]))
        return
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="r4-validation-") as name:
        work = Path(name)
        for mode in ("reference", "first", "resume", "s2"):
            subprocess.run([sys.executable, "-m", "scripts.validate_r4_process_restart", mode, str(work)], check=True)
        reference = pd.read_parquet(work / "reference.parquet")
        restarted = pd.concat([pd.read_parquet(work / "first.parquet"), pd.read_parquet(work / "resume.parquet")], ignore_index=True)
        s2 = pd.read_parquet(work / "s2.parquet")
        pd.testing.assert_frame_equal(reference, restarted, check_dtype=True, check_exact=True)
        pd.testing.assert_frame_equal(reference, s2, check_dtype=True, check_exact=True)
        assert reference.transaction_id.is_unique and len(reference) == 100_000
        with (work / "reference_state.pkl").open("rb") as f:
            ref_state = pickle.load(f)
        with (work / "resume_state.pkl").open("rb") as f:
            resumed_state = pickle.load(f)
        assert ref_state == resumed_state
        workers = {mode: json.loads((work / f"{mode}.json").read_text()) for mode in ("reference", "first", "resume", "s2")}
        assert workers["first"]["pid"] != workers["resume"]["pid"]
        result = {"rows": len(reference), "feature_count": len(FEATURES), "fresh_process_restart_equal": True,
                  "final_state_equal": True, "s0_s2_features_equal": True, "workers": workers,
                  "elapsed_seconds": time.perf_counter()-start}
    path = Path("data/development/pilots_v2/seed11_r4_process_validation.json")
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
