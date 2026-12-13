"""Export and verify each development pilot with at most two workers."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import subprocess
import sys
import time
from pathlib import Path


def process(seed, scenario):
    args = ["--seed", str(seed), "--scenario", scenario]
    mode = "behavioral" if scenario == "behavioral" else "controlled_diagnostic"
    dest = Path(f"data/development/r4_features/v1/seed{seed}/{mode}/{scenario}")
    commands = [] if (dest / "manifest.json").exists() else [[sys.executable, "-m", "scripts.export_r4_development", *args]]
    commands.append([sys.executable, "-m", "scripts.check_r4_export", *args])
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            return {"seed": seed, "scenario": scenario, "passed": False, "message": (result.stderr or result.stdout)[-3000:]}
    return {"seed": seed, "scenario": scenario, "passed": True}


def main():
    started = time.perf_counter()
    jobs = [(seed, scenario) for seed in (11,22,33,44,55) for scenario in ("behavioral", "S0", "S1", "S2", "S3", "S4")]
    output = Path("data/development/r4_features/r4_export_batch.json")
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(process, *job) for job in jobs]
        for future in as_completed(pending):
            item = future.result()
            results.append(item)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"completed": len(results), "total": len(jobs), "results": results, "seconds": time.perf_counter()-started}, indent=2), encoding="utf-8")
            print(f"{len(results)}/{len(jobs)} seed {item['seed']} {item['scenario']}: {'pass' if item['passed'] else 'FAIL'}", flush=True)
    if any(not row["passed"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
