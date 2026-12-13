import pandas as pd
import pytest

from src.fraud_detection.synthetic_generator import LOCATIONS, SyntheticConfig, create_profiles, generate
from src.fraud_detection.synthetic_behavior_validation import causal_device_novelty, causal_history, episode_summary, validate_predictive_columns


def test_merchant_and_episode_consistency():
    config = SyntheticConfig(transactions=2000, seed=42)
    _, merchants = create_profiles(config)
    events, truth, _ = generate(config)
    joined = events.merge(merchants, on="merchant_id", validate="many_to_one")
    assert all(channel in supported for channel, supported in zip(joined.channel, joined.supported_channels))
    assert all(currency in supported for currency, supported in zip(joined.currency, joined.supported_currencies))
    physical = joined[joined.channel.isin(["POS", "ATM"])]
    assert all(row.province == LOCATIONS[int(row.location_index)][0] for row in physical.itertuples())
    assert (joined.loc[joined.channel == "ATM", "merchant_category_x"] == "cash_withdrawal").all()
    combined = events.merge(truth, on="transaction_id", validate="one_to_one")
    assert pd.to_datetime(combined.timestamp).is_monotonic_increasing
    assert (pd.to_datetime(combined.label_available_at) >= pd.to_datetime(combined.timestamp)).all()
    for _, episode in combined.dropna(subset=["episode_id"]).groupby("episode_id"):
        assert episode.card_id.nunique() == 1
        assert episode.is_fraud.all() and episode.fraud_type.nunique() == 1
        assert len(episode) <= config.cluster_size


def test_causal_history_handles_ties_and_cold_start():
    rows = pd.DataFrame([
        {"transaction_id": "b", "card_id": "c", "timestamp": "2025-01-01T00:00:00Z", "latitude": 11.0, "longitude": 104.0},
        {"transaction_id": "a", "card_id": "c", "timestamp": "2025-01-01T00:00:00Z", "latitude": 11.0, "longitude": 104.0},
    ])
    result = causal_history(rows).set_index("transaction_id")
    assert result.loc["a", "prior_count_1h"] == 0
    assert pd.isna(result.loc["a", "distance_from_previous_km"])
    assert result.loc["b", "prior_count_1h"] == 1
    assert result.loc["b", "seconds_since_previous"] == 0
    assert pd.isna(result.loc["b", "speed_from_previous_kmh"])


def test_episode_metadata_cannot_be_model_input():
    with pytest.raises(ValueError, match="Unapproved"):
        validate_predictive_columns(["episode_start", "episode_end", "episode_id"])


def test_opaque_devices_and_causal_novelty():
    events, truth, _ = generate(SyntheticConfig(transactions=1000, seed=42))
    assert events.device_id.str.fullmatch(r"dev-[0-9a-f]{24}").all()
    assert not set(events.columns) & {"episode_id", "fraud_type", "is_fraud"}
    rows = pd.DataFrame([
        {"transaction_id": "a", "timestamp": "2025-01-01T00:00:00Z", "card_id": "c", "device_id": "x"},
        {"transaction_id": "b", "timestamp": "2025-01-01T00:00:00Z", "card_id": "c", "device_id": "x"},
        {"transaction_id": "c", "timestamp": "2025-01-02T00:00:00Z", "card_id": "c", "device_id": None},
    ])
    novelty = causal_device_novelty(rows)
    assert novelty.iloc[0] and not novelty.iloc[1] and pd.isna(novelty.iloc[2])


@pytest.mark.parametrize("seed", [11, 22, 42])
def test_geographic_anomalies_use_prior_event_location(seed):
    events, truth, _ = generate(SyntheticConfig(transactions=10000, seed=seed))
    checked = causal_history(events).merge(truth, on="transaction_id", validate="one_to_one")
    eligible = checked[(checked.fraud_type == "GEO_ANOMALY") & checked.distance_from_previous_km.notna()]
    legitimate = checked[(~checked.is_fraud) & checked.distance_from_previous_km.notna()]
    assert len(eligible) >= 10
    assert (eligible.distance_from_previous_km > 0).mean() > (legitimate.distance_from_previous_km > 0).mean()
    assert (legitimate.distance_from_previous_km > 0).any()


def test_episode_metadata_and_model_input_allowlist():
    config = SyntheticConfig(transactions=5000, seed=42)
    events, truth, _ = generate(config)
    summary = episode_summary(events, truth)
    assert set(summary.fraud_type) == {"CARD_TESTING", "VELOCITY"}
    assert summary.transactions.between(2, config.cluster_size).all()
    assert all(all(1 <= gap <= 2 * config.cluster_interval_seconds for gap in gaps) for gaps in summary.interval_seconds)
    validate_predictive_columns(["amount_usd", "channel", "new_device"])
    for forbidden in ("transaction_id", "customer_id", "card_id", "merchant_id", "device_id", "episode_id", "episode_start", "episode_end", "fraud_type", "generator_seed", "is_fraud", "scenario_id", "drift_regime", "label_available_at"):
        with pytest.raises(ValueError, match="Unapproved"):
            validate_predictive_columns([forbidden])


def test_speed_requires_two_physical_observations():
    rows = pd.DataFrame([
        {"transaction_id": str(i), "card_id": "c", "timestamp": f"2025-01-01T0{i}:00:00Z", "latitude": 11.0 + i, "longitude": 104.0, "channel": channel}
        for i, channel in enumerate(["POS", "E_COMMERCE", "POS", "ATM"])
    ])
    result = causal_history(rows)
    assert result.speed_from_previous_kmh.iloc[:3].isna().all()
    assert result.speed_from_previous_kmh.iloc[3] > 0


def test_label_independent_outlet_consistency_reduces_extreme_speeds():
    from dataclasses import replace
    base = SyntheticConfig(transactions=5000, seed=42, physical_consistency_strength=0)
    old, truth, _ = generate(base)
    corrected, corrected_truth, _ = generate(replace(base, physical_consistency_strength=.85))
    assert truth.is_fraud.equals(corrected_truth.is_fraud)
    assert (causal_history(corrected).speed_from_previous_kmh > 200).sum() < (causal_history(old).speed_from_previous_kmh > 200).sum()
    assert (causal_history(corrected).speed_from_previous_kmh > 200).any()
    repeated, _, _ = generate(replace(base, physical_consistency_strength=.85))
    pd.testing.assert_frame_equal(corrected, repeated)
