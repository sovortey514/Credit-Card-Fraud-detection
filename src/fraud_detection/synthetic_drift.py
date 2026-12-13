"""Controlled development diagnostics, distinct from behavioral fraud episodes."""
import numpy as np
import pandas as pd


def apply_controlled_scenario(events, truth, manifest, config):
    """Draw outcomes from observable X, independently of prior behavioral labels.

    Paired scenarios share the same underlying event and outcome random streams.
    """
    events, truth, manifest = events.copy(), truth.copy(), manifest.copy()
    timestamps = pd.to_datetime(events.timestamp, utc=True)
    days = (timestamps - pd.Timestamp("2025-01-01", tz="UTC")).dt.total_seconds().to_numpy() / 86400
    progress = np.clip((days - 158.4) / 21.6, 0, 1) if config.scenario == "S4" else (days >= 158.4).astype(float)
    level = config.drift_severity * progress
    if config.scenario == "S0":
        level = np.zeros_like(level)
    # Outcome-free transformation of X; preserve currency conversion consistency.
    if config.scenario in {"S1", "S3", "S4"}:
        amounts = events.amount_usd.to_numpy(dtype=float) * (1 + level)
        events["amount"] = np.where(events.currency == "KHR", np.round(amounts * config.khr_per_usd), np.round(amounts, 2))
        events["amount_usd"] = np.where(events.currency == "KHR", events.amount / config.khr_per_usd, events.amount)
    # A bounded logistic model over observed amount and channel; this same
    # function is used throughout S0/S1 and before W3 in every scenario.
    p0 = config.diagnostic_baseline_probability
    baseline = np.log(p0 / (1 - p0)) + .35 * np.clip(np.log1p(events.amount_usd.to_numpy(dtype=float)) - np.log(21), -3, 3)
    baseline += .2 * (events.channel.to_numpy() == "E_COMMERCE")
    if config.scenario in {"S2", "S3", "S4"}:
        baseline += level * (1.0 - 0.6 * (events.channel.to_numpy() == "E_COMMERCE"))
    probabilities = 1 / (1 + np.exp(-baseline))
    draws = np.random.default_rng(np.random.SeedSequence([config.seed, 38521])).random(len(events))
    truth["is_fraud"] = draws < probabilities
    # Behavioral episode metadata no longer describes the independently sampled outcomes.
    truth["fraud_type"] = np.where(truth.is_fraud, "CONTROLLED_DIAGNOSTIC", "NONE")
    for field in ("episode_id", "episode_start", "episode_end"):
        truth[field] = None
    truth["drift_regime"] = np.where(level > 0, "post_onset", "baseline")
    truth["scenario_id"] = config.scenario
    # Probabilities and interpolation levels are hidden oracle diagnostics only.
    truth["conditional_fraud_probability"] = probabilities
    truth["drift_level"] = level
    manifest.update({"scenario": config.scenario, "fraud_count": int(truth.is_fraud.sum()),
        "fraud_type_counts": truth.fraud_type.value_counts().to_dict(),
        "controlled_diagnostic": {"onset_day": 158.4, "severity": config.drift_severity,
            "gradual_end_day": 180, "amount_multiplier_endpoint": 2,
            "baseline_probability_at_reference": p0,
            "baseline_logit": "logit(p0)+0.35*clip(log1p(amount_usd)-log(21),-3,3)+0.2*I(ecommerce)",
            "concept_logit_delta": "level*(1-0.6*I(ecommerce))",
            "label_rng": "SeedSequence([seed,38521])", "mode": "controlled diagnostic; no attack episode attribution"},
        "limitations": ["Controlled labels are not behavioral attack labels", "No empirical Cambodian banking representativeness", "Development only; parameters require pilot and supervisor review"]})
    return events, truth, manifest
