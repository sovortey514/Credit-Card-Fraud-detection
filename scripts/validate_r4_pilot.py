"""Validate the fixed seed-11 development pilot; never accesses final seeds."""
import hashlib
import json
import pickle
import ctypes
from ctypes import wintypes
from pathlib import Path
import time

import pandas as pd
from src.fraud_detection.synthetic_features import CausalFeatureStream, FEATURES, prepare_development_fold


def peak_working_set():
    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    memory_info.restype = wintypes.BOOL
    ok = memory_info(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def main():
    root = Path("data/development/pilots_v2")
    source = root / "seed11_S0"
    t0 = time.perf_counter()
    if True:
        events = pd.read_parquet(source / "transactions.parquet")
        truth = pd.read_parquet(source / "ground_truth.parquet")
        assert len(events) == 100_000
        other = root / "seed11_S2" / "transactions.parquet"
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        hashes_match = digest(source / "transactions.parquet") == digest(other)
        assert hashes_match
        prepared = prepare_development_fold(events, truth)
        features = prepared["features"]
        assert tuple(features.columns) == FEATURES
        rows = events.sort_values(["timestamp", "transaction_id"], kind="stable").to_dict("records")
        stream = CausalFeatureStream()
        stream_rows = []
        for i, row in enumerate(rows):
            if i == len(rows) // 2:
                snapshot = pickle.dumps(stream.checkpoint(), protocol=pickle.HIGHEST_PROTOCOL)
                stream = CausalFeatureStream.restore(pickle.loads(snapshot))
            stream_rows.append(stream.process(row))
        streamed = pd.DataFrame(stream_rows, columns=FEATURES)
        ordered_indices = events.sort_values(["timestamp", "transaction_id"], kind="stable").index
        pd.testing.assert_frame_equal(features.loc[ordered_indices].reset_index(drop=True), streamed, check_dtype=False)
        counts = {}
        truth_by_id = truth.set_index("transaction_id")
        for name, part in prepared["partitions"].items():
            labels = truth_by_id.loc[part.transaction_id, "is_fraud"]
            counts[name] = {"events": len(part), "oracle_positive": int(labels.sum()), "oracle_negative": int((~labels).sum())}
            if name in prepared["eligible"]:
                available = prepared["eligible"][name].is_fraud
                counts[name].update(eligible_positive=int(available.sum()), eligible_negative=int((~available).sum()))
        result = {"dataset": str(source), "events": len(events), "features": len(FEATURES),
                  "feature_names": FEATURES, "missing": features.isna().sum().to_dict(),
                  "cold_start": int(features.card_history_empty.sum()), "partitions": counts,
                  "timestamp_ties": int(events.timestamp.duplicated().sum()),
                  "s0_s2_transaction_hash_equal": hashes_match,
                  "offline_stream_restart_parity": True,
                  "seconds": time.perf_counter() - t0}
    result["peak_working_set_bytes"] = peak_working_set()
    output = root / "seed11_S0_r4_validation.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
