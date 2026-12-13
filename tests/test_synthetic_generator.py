import pandas as pd
import pytest

from src.fraud_detection.synthetic_generator import SyntheticConfig, create_profiles, generate, write_dataset


def test_reproducible_separate_truth_and_delayed_labels():
    config = SyntheticConfig(transactions=200, cardholders=30, merchants=10, seed=42)
    events, truth, manifest = generate(config)
    repeat, repeat_truth, _ = generate(config)
    pd.testing.assert_frame_equal(events, repeat)
    pd.testing.assert_frame_equal(truth, repeat_truth)
    assert events.transaction_id.is_unique
    assert events.transaction_id.tolist() == truth.transaction_id.tolist()
    assert not ({"is_fraud", "fraud_type", "label_available_at"} & set(events.columns))
    assert (pd.to_datetime(truth.label_available_at) > pd.to_datetime(events.timestamp)).all()
    assert manifest["purpose"] == "development only"


def test_output_never_overwrites_existing_directory(tmp_path):
    output = tmp_path / "dataset"
    write_dataset(SyntheticConfig(transactions=10), output)
    before = (output / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        write_dataset(SyntheticConfig(transactions=10), output)
    assert (output / "manifest.json").read_bytes() == before


def test_configurable_delays_and_invalid_distribution():
    events, truth, _ = generate(SyntheticConfig(transactions=20, label_delay_days=(4,), label_delay_probabilities=(1.0,)))
    assert (pd.to_datetime(truth.label_available_at).sub(pd.to_datetime(events.timestamp)).dt.total_seconds() == 4 * 86400).all()
    with pytest.raises(ValueError):
        generate(SyntheticConfig(label_delay_days=(-1,), label_delay_probabilities=(1.0,)))


def test_reserved_final_seeds_are_rejected():
    with pytest.raises(ValueError, match="Reserved final"):
        generate(SyntheticConfig(transactions=1, seed=101))


def test_profile_heterogeneity_and_transaction_preferences():
    config = SyntheticConfig(transactions=12000, cardholders=30, merchants=30, seed=42)
    profiles, merchants = create_profiles(config)
    repeated, _ = create_profiles(config)
    pd.testing.assert_frame_equal(profiles, repeated)
    assert profiles.typical_amount_usd.nunique() > 20
    events, truth, _ = generate(config)
    joined = events.merge(profiles, on=["customer_id", "card_id"])
    assert (joined.channel == joined.preferred_channel).mean() > 0.7
    assert (joined.merchant_id == joined.preferred_merchant).mean() > 0.7
    assert set(events.merchant_id).issubset(set(merchants.merchant_id))
    assert events.customer_id.value_counts().max() > 3 * events.customer_id.value_counts().median()
    assert joined.groupby("customer_id").amount_usd.mean().max() > 2 * joined.groupby("customer_id").amount_usd.mean().min()
    assert events.timestamp.is_monotonic_increasing
    known = profiles.set_index("customer_id").known_device
    assert ((events.device_id != events.customer_id.map(known)) & ~truth.is_fraud).any()
    assert (events.merchant_id != joined.preferred_merchant).any()
    assert ((events.amount_usd > 100) & ~truth.is_fraud).any()
