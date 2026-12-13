import numpy as np
import pickle
from datetime import timedelta
import pandas as pd
import pytest

from src.fraud_detection.synthetic_features import (
    CausalFeatureStream, FEATURES, build_features, chronological_partitions,
    eligible_labels, fit_fold_preprocessor,
    prepare_development_fold,
)


def event(identifier, timestamp, **kwargs):
    row = dict(transaction_id=identifier, timestamp=timestamp, card_id="card1", merchant_id="merchant1",
               device_id="device1", amount_usd=10.0, currency="USD", channel="POS",
               merchant_category="retail", province="PHNOM_PENH", entry_mode="CHIP",
               is_international=False, latitude=11.5, longitude=104.9)
    row.update(kwargs)
    return row


def test_stream_offline_parity_ties_windows_and_missing():
    rows = [event("b", "2025-01-01T00:00:00Z", device_id=None),
            event("a", "2025-01-01T00:00:00Z"),
            event("c", "2025-01-01T01:00:00Z", currency="KHR", latitude=None),
            event("d", "2025-01-08T01:00:01Z")]
    frame = pd.DataFrame(rows)
    offline = build_features(frame)
    stream = CausalFeatureStream()
    result = {r["transaction_id"]: stream.process(r) for r in sorted(rows, key=lambda r: (r["timestamp"], r["transaction_id"]))}
    pd.testing.assert_frame_equal(offline.reset_index(drop=True), pd.DataFrame([result[r["transaction_id"]] for r in rows], columns=FEATURES), check_dtype=False)
    assert result["a"]["card_history_empty"] == 1
    assert result["b"]["tx_count_1h"] == 1 and result["b"]["time_since_last_tx"] == 0
    assert result["b"]["new_device_missing"] == 1
    assert result["c"]["tx_count_1h"] == 2 and result["c"]["currency_changed"] == 1
    assert result["c"]["distance_from_last_tx_missing"] == 1
    assert result["d"]["avg_amount_7d_missing"] == 1
    with pytest.raises(ValueError):
        stream.process(rows[0])


def test_partitions_and_delayed_labels():
    events = pd.DataFrame([event("a", "2025-01-01T00:00:00Z"), event("b", "2025-04-01T00:00:00Z"), event("c", "2025-05-25T00:00:00Z")])
    parts = chronological_partitions(events)
    assert [parts[k].transaction_id.tolist() for k in ("train", "selection", "evaluation")] == [["a"], ["b"], ["c"]]
    truth = pd.DataFrame({"transaction_id": ["a", "b", "c"], "is_fraud": [True, False, True], "label_available_at": ["2025-04-01T00:00:00Z", "2025-04-03T00:00:00Z", "2025-05-26T00:00:00Z"]})
    assert eligible_labels(events, truth, "2025-04-01T00:00:00Z").transaction_id.tolist() == ["a"]
    with pytest.raises(ValueError):
        chronological_partitions(pd.DataFrame([event("z", "2026-01-01T00:00:00Z")]))


def test_preprocessor_fits_training_only_and_handles_unseen_categories():
    train = build_features(pd.DataFrame([event("a", "2025-01-01T00:00:00Z"), event("b", "2025-01-02T00:00:00Z")]))
    model = fit_fold_preprocessor(train)
    future = train.copy()
    future["currency"] = "UNSEEN"
    future["amount_usd"] = 1000000
    transformed = model.transform(future)
    assert transformed.shape[0] == 2
    assert np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all()
    with pytest.raises(ValueError):
        fit_fold_preprocessor(train.assign(is_fraud=1))


def test_checkpoint_prefix_future_and_hidden_metadata():
    rows = [event("a", "2025-01-01T00:00:00Z"), event("b", "2025-01-01T00:00:00Z"), event("c", "2025-01-02T00:00:00Z")]
    baseline = build_features(pd.DataFrame(rows))
    changed = pd.DataFrame(rows)
    changed.loc[2, "amount_usd"] = 9999
    changed["is_fraud"] = True
    changed["episode_id"] = "hidden"
    pd.testing.assert_frame_equal(baseline.iloc[:2], build_features(changed).iloc[:2])
    assert not set(baseline.columns) & {"is_fraud", "episode_id", "transaction_id", "card_id", "merchant_id", "device_id", "timestamp"}
    stream = CausalFeatureStream()
    stream.process(rows[0])
    restored = CausalFeatureStream.restore(pickle.loads(pickle.dumps(stream.checkpoint())))
    assert stream.process(rows[1]) == restored.process(rows[1])
    assert stream.process(rows[2]) == restored.process(rows[2])
    with pytest.raises(ValueError):
        restored.process(rows[0])


def test_fold_caller_fits_only_eligible_training_and_hides_evaluation_labels():
    rows = [event("a", "2025-01-01T00:00:00Z"), event("b", "2025-02-01T00:00:00Z", amount_usd=30),
            event("c", "2025-04-01T00:00:00Z", amount_usd=500), event("d", "2025-05-25T00:00:00Z", amount_usd=900)]
    events = pd.DataFrame(rows)
    truth = pd.DataFrame({"transaction_id": list("abcd"), "is_fraud": [False, True, False, True],
                          "label_available_at": ["2025-01-02T00:00:00Z", "2025-05-01T00:00:00Z", "2025-04-02T00:00:00Z", "2025-05-26T00:00:00Z"]})
    result = prepare_development_fold(events, truth)
    assert result["eligible"]["train"].transaction_id.tolist() == ["a"]
    assert "evaluation" not in result["eligible"]
    scaler = result["preprocessor"].named_transformers_["numeric"].named_steps["standardscaler"]
    assert scaler.mean_[0] == 10
    altered = events.copy()
    altered.loc[2:, "amount_usd"] *= 100
    other = prepare_development_fold(altered, truth)
    np.testing.assert_array_equal(scaler.mean_, other["preprocessor"].named_transformers_["numeric"].named_steps["standardscaler"].mean_)


def test_exact_window_boundaries_and_immediate_previous_geography():
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    for seconds, feature in ((600, "tx_count_10min"), (3600, "tx_count_1h"), (86400, "tx_count_24h"), (604800, "avg_amount_7d")):
        stream = CausalFeatureStream()
        stream.process(event("a", start.isoformat()))
        out = stream.process(event("b", (start + timedelta(seconds=seconds)).isoformat()))
        assert out[feature] == (10 if feature == "avg_amount_7d" else 1)
        stream = CausalFeatureStream()
        stream.process(event("a", start.isoformat()))
        out = stream.process(event("b", (start + timedelta(seconds=seconds + 1)).isoformat()))
        assert np.isnan(out[feature]) if feature == "avg_amount_7d" else out[feature] == 0
    stream = CausalFeatureStream()
    stream.process(event("a", start.isoformat(), latitude=0, longitude=0))
    result = stream.process(event("b", (start + timedelta(seconds=1)).isoformat(), latitude=0, longitude=1))
    assert result["distance_from_last_tx"] == pytest.approx(111.195, abs=.01)
    stream.process(event("c", (start + timedelta(seconds=2)).isoformat(), latitude=None))
    result = stream.process(event("d", (start + timedelta(seconds=3)).isoformat(), latitude=0))
    assert np.isnan(result["distance_from_last_tx"])
