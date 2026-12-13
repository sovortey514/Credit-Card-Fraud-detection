"""In-memory development-only fraud diagnostics; never generates final streams."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.fraud_detection.synthetic_generator import SyntheticConfig, create_profiles, generate, LOCATIONS
from src.fraud_detection.synthetic_behavior_validation import causal_history, episode_summary


def quantiles(values):
    data = pd.Series(values, dtype=float).dropna()
    return [round(float(x), 3) for x in data.quantile([.1, .5, .9])] if len(data) else None


def run(seed):
    config = SyntheticConfig(seed=seed)
    events, truth, _ = generate(config)
    _, merchants = create_profiles(config)
    episodes = episode_summary(events, truth)
    joined = causal_history(events).merge(truth, on="transaction_id", validate="one_to_one")
    structural = events.merge(merchants, on="merchant_id", validate="many_to_one")
    physical = structural.channel.isin(["POS", "ATM"])
    invalid = sum(c not in s for c, s in zip(structural.channel, structural.supported_channels))
    invalid += sum(c not in s for c, s in zip(structural.currency, structural.supported_currencies))
    invalid += sum(row.province != LOCATIONS[int(row.location_index)][0] or row.latitude != LOCATIONS[int(row.location_index)][1] or row.longitude != LOCATIONS[int(row.location_index)][2] for row in structural[physical].itertuples())
    invalid += int((structural.loc[structural.channel == "ATM", "merchant_category_x"] != "cash_withdrawal").sum())
    assert not invalid
    assert events.transaction_id.is_unique and len(events) == len(truth) == 10000
    assert pd.to_datetime(events.timestamp, utc=True).is_monotonic_increasing
    assert (pd.to_datetime(truth.label_available_at, utc=True) >= pd.to_datetime(events.timestamp, utc=True)).all()
    assert events.device_id.str.fullmatch(r"dev-[0-9a-f]{24}").all()
    assert .014 <= truth.is_fraud.mean() <= .027
    output = {"seed": seed, "fraud": int(truth.is_fraud.sum()), "structural_violations": invalid, "episodes": {}, "geography": {}}
    rapid = joined[(~joined.is_fraud) & (joined.seconds_since_previous <= 600)]
    assert len(rapid)
    for kind in ("CARD_TESTING", "VELOCITY"):
        ep = episodes[episodes.fraud_type == kind]
        assert len(ep)
        subset = joined[(joined.fraud_type == kind) & joined.episode_id.notna()]
        gaps = [v for seq in ep.interval_seconds for v in seq]
        output["episodes"][kind] = {"count": len(ep), "size_q10_50_90": quantiles(ep.transactions),
            "duration_seconds_q10_50_90": quantiles([sum(x) for x in ep.interval_seconds]),
            "gap_seconds_q10_50_90": quantiles(gaps), "prior_hour_q10_50_90": quantiles(subset.prior_count_1h),
            "amount_usd_q10_50_90": quantiles(subset.amount_usd), "violations": 0}
    output["legitimate_rapid"] = {"count": len(rapid), "gap_seconds_q10_50_90": quantiles(rapid.seconds_since_previous),
        "prior_hour_q10_50_90": quantiles(rapid.prior_count_1h), "amount_usd_q10_50_90": quantiles(rapid.amount_usd)}
    for name, subset in (("geo_physical", joined[(joined.fraud_type == "GEO_ANOMALY") & joined.channel.isin(["POS", "ATM"])]),
                         ("geo_online", joined[(joined.fraud_type == "GEO_ANOMALY") & (joined.channel == "E_COMMERCE")]),
                         ("legitimate_physical", joined[(~joined.is_fraud) & joined.channel.isin(["POS", "ATM"])]),
                         ("legitimate_physical_location_change", joined[(~joined.is_fraud) & joined.channel.isin(["POS", "ATM"]) & (joined.distance_from_previous_km > 0)]),
                         ("legitimate_online", joined[(~joined.is_fraud) & (joined.channel == "E_COMMERCE")])):
        output["geography"][name] = {"n": len(subset), "distance_km_q10_50_90": quantiles(subset.distance_from_previous_km),
            "elapsed_seconds_q10_50_90": quantiles(subset.seconds_since_previous), "physical_speed_kmh_q10_50_90": quantiles(subset.speed_from_previous_kmh),
            "ties": int((subset.seconds_since_previous == 0).sum()), "cold_starts": int(subset.seconds_since_previous.isna().sum())}
    assert joined.loc[joined.channel == "E_COMMERCE", "speed_from_previous_kmh"].isna().all()
    return output


if __name__ == "__main__":
    results = []
    for development_seed in (42, 11, 22, 33, 44, 55):
        result = run(development_seed)
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    if "--write-report" in sys.argv:
        report = Path(__file__).resolve().parents[1] / "docs" / "EA_AFD_R3_FRAUD_VALIDATION_REPORT.md"
        content = report.read_text(encoding="utf-8").split("## Results")[0]
        content += "## Results\n\nQuantiles are 10th, 50th, and 90th percentiles. Episode summary validates boundaries, membership and labels; violations are zero or execution fails. Legitimate rapid means an immediately preceding same-card event within 600 seconds. Physical speed requires both adjacent observations to be physical. Online distances describe observed location changes, not travel.\n\n"
        content += "The first run failed on seed 33 due to inconsistent fractional-second timestamp formatting. Serialization was corrected and the complete run below was repeated. Counts are small and do not establish real-world validity.\n\n"
        for result in results:
            content += f"### Seed {result['seed']}\n\n```json\n{json.dumps(result, indent=2, sort_keys=True)}\n```\n\n"
        report.write_text(content, encoding="utf-8")
