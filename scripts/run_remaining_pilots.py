"""Run the authorized remaining development pilots after the seed-11 gate."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.assess_pilot_support import assess
from scripts.validate_paired_pilots import validate

DEST = ROOT / "data/development/pilots_v2"
SCENARIOS = ("behavioral", "S0", "S1", "S2", "S3", "S4")


def assess_and_save(name):
    result = assess(DEST / name)
    report = json.loads((DEST / name / "validation_report.json").read_text(encoding="utf-8"))
    if not report["structural_valid"]:
        raise ValueError(f"Structural validation failed: {name}")
    (DEST / f"{name}_support.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def create(seed, scenario):
    name = f"seed{seed}_{scenario}"
    path = DEST / name
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    start = time.perf_counter()
    command = [sys.executable, "-m", "scripts.generate_synthetic", "--output", str(path), "--transactions", "100000", "--cardholders", "500", "--merchants", "500", "--seed", str(seed), "--scenario", scenario, "--drift-severity", "0.5"]
    subprocess.run(command, cwd=ROOT, check=True)
    elapsed = time.perf_counter() - start
    result = assess_and_save(name)
    result["generation_seconds"] = elapsed
    (DEST / f"{name}_runtime.json").write_text(json.dumps({"generation_seconds": elapsed, "peak_memory": None, "note": "Per-process peak memory not recorded by batch runner"}, indent=2), encoding="utf-8")
    print(f"{name} complete, {elapsed:.1f}s, {result['size_bytes']} bytes", flush=True)
    return name


if __name__ == "__main__":
    for scenario in SCENARIOS:
        name = f"seed11_{scenario}"
        assess_and_save(name)
    paired = validate(DEST, 11)
    (DEST / "seed11_paired_validation.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    print("seed11 gate passed; starting remaining development seeds", flush=True)
    for seed in (22, 33, 44, 55):
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda scenario: create(seed, scenario), SCENARIOS))
        paired = validate(DEST, seed)
        (DEST / f"seed{seed}_paired_validation.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
        print(f"seed{seed} paired validation passed", flush=True)
