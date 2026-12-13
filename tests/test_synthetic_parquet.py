import hashlib
import json
import pandas as pd
import pytest

from src.fraud_detection.synthetic_dataset_validation import validate_dataset
from src.fraud_detection.synthetic_generator import SyntheticConfig, generate, write_dataset


@pytest.mark.parametrize("scenario", ["behavioral", "S3"])
def test_parquet_roundtrip_and_hashes(tmp_path, scenario):
    config = SyntheticConfig(transactions=300, scenario=scenario)
    output = tmp_path / scenario
    write_dataset(config, output)
    events = pd.read_parquet(output / "transactions.parquet")
    truth = pd.read_parquet(output / "ground_truth.parquet")
    original, original_truth, _ = generate(config)
    original.timestamp = pd.to_datetime(original.timestamp, utc=True)
    for col in ("label_available_at", "episode_start", "episode_end"):
        original_truth[col] = pd.to_datetime(original_truth[col], utc=True)
    pd.testing.assert_frame_equal(events, original)
    pd.testing.assert_frame_equal(truth, original_truth)
    assert not ({"is_fraud", "scenario_id", "conditional_fraud_probability"} & set(events))
    report = json.loads((output / "validation_report.json").read_text())
    assert report["structural_valid"] and all(w["insufficient_500"] for w in report["statistics"]["monitoring_windows"])
    manifest = json.loads((output / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        write_dataset(config, output)


def test_validation_rejects_schema_leakage_and_inconsistent_values():
    config = SyntheticConfig(transactions=300)
    events, truth, _ = generate(config)
    assert validate_dataset(events.drop(columns=["amount"]), truth, config)["structural_valid"] is False
    bad = events.copy()
    bad["is_fraud"] = truth.is_fraud
    assert not validate_dataset(bad, truth, config)["structural_valid"]
    bad = events.copy()
    bad.loc[0, "amount_usd"] = -1
    assert not validate_dataset(bad, truth, config)["structural_valid"]
    bad = truth.copy()
    bad.loc[0, "label_available_at"] = "2020-01-01T00:00:00Z"
    assert not validate_dataset(events, bad, config)["structural_valid"]
