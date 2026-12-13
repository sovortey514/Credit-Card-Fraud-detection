from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.fraud_detection.synthetic_generator import SyntheticConfig, generate
from src.fraud_detection.synthetic_behavior_validation import validate_predictive_columns


@pytest.fixture(scope="module")
def streams():
    config = SyntheticConfig(transactions=5000, seed=42)
    return {scenario: generate(replace(config, scenario=scenario)) for scenario in ("S0", "S1", "S2", "S3", "S4")}


def test_pure_concept_preserves_inputs_and_changes_conditional_probability(streams):
    s0, t0, _ = streams["S0"]
    s2, t2, _ = streams["S2"]
    pd.testing.assert_frame_equal(s0, s2)
    pre = pd.to_datetime(s0.timestamp, utc=True) < pd.Timestamp("2025-06-08T09:36:00Z")
    assert np.array_equal(t0.loc[pre, "conditional_fraud_probability"], t2.loc[pre, "conditional_fraud_probability"])
    assert (t2.loc[~pre, "conditional_fraud_probability"] > t0.loc[~pre, "conditional_fraud_probability"]).all()
    assert (t0.loc[pre, "is_fraud"] == t2.loc[pre, "is_fraud"]).all()


def test_covariate_conditional_mechanism_and_gradual_schedule(streams):
    s0, t0, _ = streams["S0"]
    s1, t1, _ = streams["S1"]
    s3, t3, _ = streams["S3"]
    s4, t4, _ = streams["S4"]
    p = 1 / (1 + np.exp(-(np.log(.02 / .98) + .35 * np.clip(np.log1p(s1.amount_usd) - np.log(21), -3, 3) + .2 * (s1.channel == "E_COMMERCE"))))
    np.testing.assert_allclose(t1.conditional_fraud_probability, p)
    assert (s1.amount_usd != s0.amount_usd).any()
    pd.testing.assert_frame_equal(s1, s3)
    assert (t3.conditional_fraud_probability >= t1.conditional_fraud_probability).all()
    assert t4.drift_level.between(0, .5).all()
    assert ((t4.drift_level > 0) & (t4.drift_level < .5)).any()
    assert ((s4.amount_usd != s0.amount_usd) & (t4.drift_level > 0)).any()


def test_diagnostic_truth_separation_and_delays(streams):
    for events, truth, manifest in streams.values():
        assert "conditional_fraud_probability" not in events and "drift_level" not in events
        assert truth.episode_id.isna().all()
        assert (pd.to_datetime(truth.label_available_at, utc=True) >= pd.to_datetime(events.timestamp, utc=True)).all()
        assert manifest["controlled_diagnostic"]["onset_day"] == 158.4
    for field in ("conditional_fraud_probability", "drift_level"):
        with pytest.raises(ValueError):
            validate_predictive_columns([field])


def test_zero_severity_matches_control_and_reserved_seeds_rejected(streams):
    events, truth, _ = generate(SyntheticConfig(transactions=5000, seed=42, scenario="S3", drift_severity=0))
    pd.testing.assert_frame_equal(events, streams["S0"][0])
    np.testing.assert_array_equal(truth.is_fraud, streams["S0"][1].is_fraud)
    with pytest.raises(ValueError):
        generate(SyntheticConfig(seed=101, scenario="S2"))


def test_configured_baseline_and_severity_endpoints(streams):
    from src.fraud_detection.synthetic_drift import apply_controlled_scenario
    ref, truth, manifest = streams["S0"]
    for scenario in ("S1", "S2", "S3", "S4"):
        config = SyntheticConfig(transactions=5000, seed=42, scenario=scenario, drift_severity=0)
        x, y, _ = apply_controlled_scenario(ref, truth, manifest, config)
        pd.testing.assert_frame_equal(x, ref)
        np.testing.assert_array_equal(y.is_fraud, truth.is_fraud)
    config = SyntheticConfig(transactions=5000, seed=42, scenario="S3", drift_severity=1, diagnostic_baseline_probability=.04)
    x, y, meta = apply_controlled_scenario(ref, truth, manifest, config)
    assert meta["controlled_diagnostic"]["baseline_probability_at_reference"] == .04
    assert y.conditional_fraud_probability.mean() > truth.conditional_fraud_probability.mean()
    assert y.drift_level.max() == 1
    assert (x.amount_usd > ref.amount_usd).any()
    with pytest.raises(ValueError):
        SyntheticConfig(diagnostic_baseline_probability=1).validate()
