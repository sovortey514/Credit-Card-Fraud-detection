"""Run preregistered in-memory engineering diagnostics on development seeds."""
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.fraud_detection.synthetic_generator import SyntheticConfig, generate, create_profiles, LOCATIONS
from src.fraud_detection.synthetic_behavior_validation import causal_history
from src.fraud_detection.synthetic_drift import apply_controlled_scenario

SEEDS = (42, 11, 22, 33, 44, 55)
BOUNDS = (144, 151.2, 158.4, 165.6, 172.8, 180)


def validate(seed):
    base = SyntheticConfig(seed=seed)
    events, truth, manifest = generate(base)
    _, merchants = create_profiles(base)
    streams = {scenario: apply_controlled_scenario(events, truth, manifest, replace(base, scenario=scenario))
               for scenario in ("S0", "S1", "S2", "S3", "S4")}
    ref, ref_truth, _ = streams["S0"]
    pd.testing.assert_frame_equal(ref, streams["S2"][0], check_exact=True)
    pd.testing.assert_frame_equal(causal_history(ref), causal_history(streams["S2"][0]), check_exact=True)
    day = (pd.to_datetime(ref.timestamp, utc=True) - pd.Timestamp("2025-01-01", tz="UTC")).dt.total_seconds() / 86400
    pre, post = day < 158.4, day >= 158.4
    result = {"seed": seed, "baseline_conditional_probability": base.diagnostic_baseline_probability, "paired_s2_observables_and_history_equal": True, "scenarios": {}}
    for scenario, (x, y, _) in streams.items():
        pd.testing.assert_frame_equal(ref.loc[pre], x.loc[pre], check_exact=True)
        np.testing.assert_allclose(ref_truth.loc[pre, "conditional_fraud_probability"], y.loc[pre, "conditional_fraud_probability"], atol=1e-12, rtol=0)
        assert (ref_truth.loc[pre, "is_fraud"] == y.loc[pre, "is_fraud"]).all()
        assert len(x) == 10000 and x.transaction_id.is_unique and list(x.transaction_id) == list(y.transaction_id)
        assert (pd.to_datetime(y.label_available_at, utc=True) >= pd.to_datetime(x.timestamp, utc=True)).all()
        joined = x.merge(merchants, on="merchant_id", validate="many_to_one")
        assert all(c in s for c, s in zip(joined.channel, joined.supported_channels))
        assert all(c in s for c, s in zip(joined.currency, joined.supported_currencies))
        assert all(row.province == LOCATIONS[int(row.location_index)][0] and row.latitude == LOCATIONS[int(row.location_index)][1] and row.longitude == LOCATIONS[int(row.location_index)][2] for row in joined[joined.channel.isin(["POS", "ATM"])].itertuples())
        assert (joined.loc[joined.channel == "ATM", "merchant_category_x"] == "cash_withdrawal").all()
        assert y.episode_id.isna().all()
        expected_level = np.zeros(len(day)) if scenario == "S0" else .5 * (np.clip((day - 158.4) / 21.6, 0, 1) if scenario == "S4" else post.astype(float))
        np.testing.assert_allclose(y.drift_level, expected_level, atol=1e-12, rtol=0)
        logit = np.log(.02 / .98) + .35 * np.clip(np.log1p(x.amount_usd) - np.log(21), -3, 3) + .2 * (x.channel == "E_COMMERCE")
        if scenario in ("S2", "S3", "S4"):
            logit += expected_level * (1 - .6 * (x.channel == "E_COMMERCE"))
        np.testing.assert_allclose(y.conditional_fraud_probability, 1 / (1 + np.exp(-logit)), atol=1e-12, rtol=0)
        if scenario in ("S1", "S3", "S4"):
            assert (x.loc[post, "amount_usd"] > ref.loc[post, "amount_usd"]).any()
        if scenario in ("S2", "S3", "S4"):
            assert (y.loc[post, "conditional_fraud_probability"] > streams["S1" if scenario == "S3" else "S0"][1].loc[post, "conditional_fraud_probability"]).any()
        windows = []
        for i in range(5):
            mask = (day >= BOUNDS[i]) & (day < BOUNDS[i + 1])
            amounts = x.loc[mask, "amount_usd"]
            count, fraud = int(mask.sum()), int(y.loc[mask, "is_fraud"].sum())
            windows.append({"window": f"W{i+1}", "n": count, "fraud": fraud, "prevalence": fraud / count if count else None,
                "mean_oracle_probability": float(y.loc[mask, "conditional_fraud_probability"].mean()) if count else None,
                "amount_mean": float(amounts.mean()) if count else None, "amount_median": float(amounts.median()) if count else None,
                "amount_p90": float(amounts.quantile(.9)) if count else None, "mean_level": float(y.loc[mask, "drift_level"].mean()) if count else None,
                "insufficient_support": count < 500 or fraud < 10})
        result["scenarios"][scenario] = {"windows": windows, "pre_onset_equal": True, "structural_violations": 0,
            "mean_amount_delta_post": float((x.loc[post, "amount_usd"] - ref.loc[post, "amount_usd"]).mean()),
            "mean_probability_delta_post": float((y.loc[post, "conditional_fraud_probability"] - ref_truth.loc[post, "conditional_fraud_probability"]).mean())}
    w = result["scenarios"]["S0"]["windows"]
    a, b = (day >= 144) & (day < 158.4), (day >= 158.4) & (day < 180)
    median_ratio = float(ref.loc[b, "amount_usd"].median() / ref.loc[a, "amount_usd"].median() - 1)
    prevalence_difference = float(ref_truth.loc[b, "is_fraud"].mean() - ref_truth.loc[a, "is_fraud"].mean())
    result["s0_screen"] = {"median_relative_change": median_ratio, "prevalence_difference": prevalence_difference,
        "flag": abs(median_ratio) > .25 or abs(prevalence_difference) > .02}
    return result


if __name__ == "__main__":
    results = []
    for seed in SEEDS:
        result = validate(seed)
        results.append(result)
        print(f"seed {seed}: complete; S0 flag={result['s0_screen']['flag']}", flush=True)
    report = Path(__file__).resolve().parents[1] / "docs/EA_AFD_R3_DRIFT_VALIDATION_REPORT.md"
    content = report.read_text(encoding="utf-8").split("## Results")[0]
    content += "## Results\n\nAll strict assertions completed for the six listed seeds. S0 screens and support flags are reported rather than treated as proof of stationarity or power. All episode support is not applicable to controlled labels.\n\n"
    for result in results:
        content += f"### Seed {result['seed']}\n\n```json\n{json.dumps(result, indent=2)}\n```\n\n"
    report.write_text(content, encoding="utf-8")
