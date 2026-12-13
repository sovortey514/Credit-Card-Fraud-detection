"""Recheck the 30 existing R3-G development pilots; never access final seeds."""
import json
import time
from pathlib import Path

from scripts.assess_pilot_support import assess
from scripts.validate_paired_pilots import validate


def main():
    root = Path("data/development/pilots_v2")
    results = {"datasets": {}, "paired": {}, "errors": []}
    start = time.perf_counter()
    for seed in (11, 22, 33, 44, 55):
        for scenario in ("behavioral", "S0", "S1", "S2", "S3", "S4"):
            name = f"seed{seed}_{scenario}"
            try:
                path = root / name
                manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                report = json.loads((path / "validation_report.json").read_text(encoding="utf-8"))
                support = assess(path)
                expected_mode = "behavioral" if scenario == "behavioral" else "controlled_diagnostic"
                assert manifest["seed"] == seed and manifest["config"]["scenario"] == scenario
                assert manifest["generation_mode"] == expected_mode
                assert manifest["transaction_count"] == 100000 and report["structural_valid"]
                assert len(support["label_support"]) == 18 and all(row["meets_gate"] for row in support["label_support"])
                results["datasets"][name] = {"hashes_valid": True, "recorded_structural_valid": True,
                    "support_windows_passed": 18, "size_bytes": support["size_bytes"],
                    "manifest_scenario": manifest["scenario"],
                    "geography": support["geography"], "behavioral_overlap": support["behavioral_overlap"]}
            except Exception as exc:
                results["errors"].append({"dataset": name, "error": repr(exc)})
        try:
            results["paired"][str(seed)] = validate(root, seed)
        except Exception as exc:
            results["errors"].append({"seed": seed, "paired_error": repr(exc)})
    results["elapsed_seconds"] = time.perf_counter() - start
    results["development_checks_passed"] = len(results["datasets"]) == 30 and len(results["paired"]) == 5 and not results["errors"]
    target = root / "r3g_independent_audit.json"
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"datasets": len(results["datasets"]), "paired": len(results["paired"]), "errors": results["errors"], "seconds": results["elapsed_seconds"]}, indent=2))
    if results["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
