"""Check paired controlled pilot streams without using future labels as features."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def validate(root, seed, scenarios=("S1", "S2", "S3", "S4")):
    root = Path(root)
    def read(scenario):
        path = root / f"seed{seed}_{scenario}"
        return pd.read_parquet(path / "transactions.parquet"), pd.read_parquet(path / "ground_truth.parquet")
    ref, reference = read("S0")
    days = (ref.timestamp - pd.Timestamp("2025-01-01", tz="UTC")).dt.total_seconds() / 86400
    pre, post = days < 158.4, days >= 158.4
    early, late = (days >= 144) & (days < 158.4), (days >= 158.4) & (days < 180)
    results = {"S0_screen": {"early_prevalence": float(reference.loc[early, "is_fraud"].mean()),
        "late_prevalence": float(reference.loc[late, "is_fraud"].mean()),
        "early_amount_median": float(ref.loc[early, "amount_usd"].median()),
        "late_amount_median": float(ref.loc[late, "amount_usd"].median()),
        "note": "descriptive only; does not establish stationarity"}}
    for scenario in scenarios:
        events, truth = read(scenario)
        pd.testing.assert_frame_equal(ref.loc[pre], events.loc[pre], check_exact=True)
        np.testing.assert_array_equal(reference.loc[pre, "is_fraud"], truth.loc[pre, "is_fraud"])
        if scenario == "S2":
            pd.testing.assert_frame_equal(ref, events, check_exact=True)
        level = np.where(post, .5, 0.0) if scenario != "S4" else .5 * np.clip((days - 158.4) / 21.6, 0, 1)
        np.testing.assert_allclose(truth.drift_level, level, rtol=0, atol=1e-12)
        logit = np.log(.02 / .98) + .35 * np.clip(np.log1p(events.amount_usd) - np.log(21), -3, 3) + .2 * (events.channel == "E_COMMERCE")
        if scenario in ("S2", "S3", "S4"):
            logit += level * (1 - .6 * (events.channel == "E_COMMERCE"))
        np.testing.assert_allclose(truth.conditional_fraud_probability, 1 / (1 + np.exp(-logit)), rtol=0, atol=1e-12)
        results[scenario] = {"pre_onset_equal": True, "s0_s2_observable_and_history_equal": scenario == "S2",
            "post_amount_mean_difference": float((events.loc[post, "amount_usd"] - ref.loc[post, "amount_usd"]).mean()),
            "post_probability_mean_difference": float((truth.loc[post, "conditional_fraud_probability"] - reference.loc[post, "conditional_fraud_probability"]).mean())}
    return results


if __name__ == "__main__":
    print(json.dumps(validate(sys.argv[1], int(sys.argv[2])), indent=2))
