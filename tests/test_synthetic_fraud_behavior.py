import pandas as pd
import pytest

from src.fraud_detection.synthetic_generator import SyntheticConfig, generate
from src.fraud_detection.synthetic_behavior_validation import causal_device_novelty


@pytest.mark.parametrize("seed", [11, 22, 42])
def test_fraud_mechanisms_are_reproducible_and_overlap(seed):
    config = SyntheticConfig(transactions=12000, cardholders=50, merchants=50, seed=seed)
    events, truth, _ = generate(config)
    repeat, repeated_truth, _ = generate(config)
    pd.testing.assert_frame_equal(events, repeat)
    pd.testing.assert_frame_equal(truth, repeated_truth)
    frame = events.join(truth.drop(columns="transaction_id"))
    assert len(frame) == 12000
    assert 0.014 < frame.is_fraud.mean() < 0.027
    assert set(frame.fraud_type) == {"NONE", "CARD_TESTING", "HIGH_VALUE", "DEVICE_ANOMALY", "GEO_ANOMALY", "VELOCITY", "E_COMMERCE"}
    assert frame.timestamp.is_monotonic_increasing
    assert (pd.to_datetime(frame.label_available_at) >= pd.to_datetime(frame.timestamp)).all()
    assert frame.loc[frame.fraud_type == "CARD_TESTING", "amount_usd"].median() < frame.loc[~frame.is_fraud, "amount_usd"].median()
    assert frame.loc[frame.fraud_type == "HIGH_VALUE", "amount_usd"].median() > frame.loc[~frame.is_fraud, "amount_usd"].median()
    frame["novel_device"] = causal_device_novelty(events)
    assert frame.loc[frame.fraud_type == "DEVICE_ANOMALY", "novel_device"].mean() > 0.4
    assert (frame.loc[frame.fraud_type == "E_COMMERCE", "channel"] == "E_COMMERCE").mean() > 0.5
    assert frame.loc[~frame.is_fraud, "novel_device"].any()
    assert (frame.loc[frame.is_fraud, "channel"] == "POS").any()
    assert not {"is_fraud", "fraud_type"} & set(events.columns)
