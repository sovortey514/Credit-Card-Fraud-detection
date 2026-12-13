"""Structural and descriptive quality checks for development datasets."""
import numpy as np
import pandas as pd

from .synthetic_behavior_validation import HIDDEN_GROUND_TRUTH, causal_device_novelty, causal_history, episode_summary
from .synthetic_generator import LOCATIONS, create_profiles

EVENT_COLUMNS = {"transaction_id", "timestamp", "customer_id", "card_id", "merchant_id", "merchant_category", "amount", "currency", "amount_usd", "channel", "province", "latitude", "longitude", "device_id", "entry_mode", "is_international"}
TRUTH_COLUMNS = {"transaction_id", "is_fraud", "fraud_type", "drift_regime", "label_available_at", "generator_seed", "scenario_id", "episode_id", "episode_start", "episode_end"}


def validate_dataset(events, truth, config):
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    missing = (EVENT_COLUMNS - set(events)) | (TRUTH_COLUMNS - set(truth))
    if missing:
        return {"structural_valid": False, "errors": [f"Missing required columns: {sorted(missing)}"], "limitations": []}
    check(not (set(events) & HIDDEN_GROUND_TRUTH), "Hidden truth metadata in transaction table")
    check(len(events) == len(truth) == config.transactions, "Incorrect row counts")
    check(events.transaction_id.is_unique and truth.transaction_id.is_unique and set(events.transaction_id) == set(truth.transaction_id), "IDs must join one-to-one")
    if errors:
        return {"structural_valid": False, "errors": errors, "limitations": []}
    frame = events.merge(truth, on="transaction_id", validate="one_to_one")
    check(not events[list(EVENT_COLUMNS)].isna().any().any(), "Missing transaction values")
    check(not truth[["transaction_id", "is_fraud", "fraud_type", "drift_regime", "label_available_at", "generator_seed", "scenario_id"]].isna().any().any(), "Missing required truth values")
    for col, pattern in (("transaction_id", r"tx-\d{8}"), ("customer_id", r"customer-\d{6}"), ("card_id", r"card-\d{6}"), ("merchant_id", r"merchant-\d{6}"), ("device_id", r"dev-[0-9a-f]{24}")):
        check(events[col].astype("string").str.fullmatch(pattern).fillna(False).all(), f"Invalid {col}")
    check(pd.api.types.is_bool_dtype(truth.is_fraud) and pd.api.types.is_bool_dtype(events.is_international), "Boolean fields have invalid type")
    check(pd.api.types.is_integer_dtype(truth.generator_seed) and (truth.generator_seed == config.seed).all(), "Invalid generator seed")
    for col in ("amount", "amount_usd", "latitude", "longitude"):
        check(pd.api.types.is_numeric_dtype(events[col]) and np.isfinite(events[col]).all(), f"Invalid numeric field {col}")
    if errors:
        return {"structural_valid": False, "errors": errors, "limitations": []}
    ts = pd.to_datetime(frame.timestamp, utc=True, errors="coerce")
    arrivals = pd.to_datetime(frame.label_available_at, utc=True, errors="coerce")
    for column in (events.timestamp, truth.label_available_at):
        if isinstance(column.dtype, pd.DatetimeTZDtype):
            check(str(column.dt.tz) == "UTC", "Timestamp timezone must be UTC")
        else:
            check(column.astype("string").str.contains(r"(?:Z|[+-]00:00)$", regex=True).fillna(False).all(), "Timestamps must include a UTC timezone")
    check(ts.notna().all() and ts.is_monotonic_increasing, "Invalid or unordered timestamps")
    origin_seconds = pd.Timestamp("2025-01-01", tz="UTC").timestamp()
    event_seconds = ts.dt.as_unit("ns").astype("int64") / 1_000_000_000
    check(((event_seconds >= origin_seconds) & (event_seconds < origin_seconds + config.days * 86400)).all(), "Timestamp outside simulation horizon")
    check(arrivals.notna().all() and (arrivals >= ts).all(), "Invalid label availability")
    check(events.currency.isin(["USD", "KHR"]).all() and events.channel.isin(["POS", "ATM", "E_COMMERCE"]).all(), "Invalid currency or channel")
    check((events.amount > 0).all() and (events.amount_usd > 0).all(), "Nonpositive amount")
    check(np.allclose(events.amount_usd, np.where(events.currency == "KHR", events.amount / config.khr_per_usd, events.amount), rtol=0, atol=1e-9), "Currency conversion mismatch")
    profiles, merchants = create_profiles(config)
    check(set(zip(events.customer_id, events.card_id)).issubset(set(zip(profiles.customer_id, profiles.card_id))), "Invalid customer/card relation")
    joined = events.merge(merchants, on="merchant_id", how="left", validate="many_to_one")
    check(joined.supported_channels.notna().all(), "Unknown merchant")
    if joined.supported_channels.notna().all():
        check(all(c in s for c, s in zip(joined.channel, joined.supported_channels)), "Merchant channel mismatch")
        check(all(c in s for c, s in zip(joined.currency, joined.supported_currencies)), "Merchant currency mismatch")
        physical = joined[joined.channel.isin(["POS", "ATM"])]
        check(all((r.province, r.latitude, r.longitude) == LOCATIONS[int(r.location_index)] for r in physical.itertuples()), "Physical outlet location mismatch")
        check((joined.merchant_category_x == joined.merchant_category_y).all(), "Merchant category mismatch")
        check((joined.loc[joined.channel == "ATM", "merchant_category_x"] == "cash_withdrawal").all(), "Invalid ATM category")
    check(events.entry_mode.equals(events.channel.map({"POS": "CHIP", "ATM": "ATM", "E_COMMERCE": "ONLINE"})), "Entry mode mismatch")
    check(((~truth.is_fraud) == (truth.fraud_type == "NONE")).all(), "Fraud label/type mismatch")
    if config.scenario == "behavioral":
        check(truth.fraud_type.isin(["NONE", "CARD_TESTING", "HIGH_VALUE", "DEVICE_ANOMALY", "GEO_ANOMALY", "VELOCITY", "E_COMMERCE"]).all(), "Unknown behavioral fraud type")
        check((truth.episode_id.notna() == truth.episode_start.notna()).all() and (truth.episode_id.notna() == truth.episode_end.notna()).all(), "Incomplete episode metadata")
        try:
            episodes = episode_summary(events, truth)
        except ValueError as exc:
            errors.append(str(exc)); episodes = pd.DataFrame()
    else:
        episodes = pd.DataFrame()
        check(truth.episode_id.isna().all() and truth.fraud_type.isin(["NONE", "CONTROLLED_DIAGNOSTIC"]).all(), "Invalid diagnostic truth")
        check({"conditional_fraud_probability", "drift_level"}.issubset(truth.columns), "Missing diagnostic oracle fields")
        if {"conditional_fraud_probability", "drift_level"}.issubset(truth.columns):
            check(truth.conditional_fraud_probability.between(0, 1).all() and truth.drift_level.between(0, 1).all(), "Invalid diagnostic oracle values")
    if errors:
        return {"structural_valid": False, "errors": errors, "limitations": []}
    history = causal_history(events)
    novelty = causal_device_novelty(events)
    days = (ts - pd.Timestamp("2025-01-01", tz="UTC")).dt.total_seconds() / 86400
    def windows(bounds):
        rows = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            mask = (days >= start) & (days < end)
            n = int(mask.sum())
            row = {"start_day": start, "end_day": end, "transactions": n, "fraud": int(frame.loc[mask, "is_fraud"].sum()), "insufficient_500": n < 500}
            if config.scenario != "behavioral":
                row.update({"mean_oracle_probability": float(frame.loc[mask, "conditional_fraud_probability"].mean()) if n else None,
                            "mean_drift_level": float(frame.loc[mask, "drift_level"].mean()) if n else None})
            rows.append(row)
        return rows
    final = windows([144, 151.2, 158.4, 165.6, 172.8, 180])
    monitoring = windows(list(range(144, 181, 2)))
    speed = history.speed_from_previous_kmh.dropna()
    stats = {"transactions": len(events), "fraud": int(truth.is_fraud.sum()), "fraud_prevalence": float(truth.is_fraud.mean()),
        "active_customers": int(events.customer_id.nunique()), "active_merchants": int(events.merchant_id.nunique()),
        "amount_usd_quantiles": {str(k): float(v) for k, v in events.amount_usd.quantile([.1, .5, .9, .99]).items()},
        "channels": events.channel.value_counts().to_dict(), "currencies": events.currency.value_counts().to_dict(),
        "fraud_types": truth.fraud_type.value_counts().to_dict(), "episodes": len(episodes),
        "episode_size_counts": episodes.transactions.value_counts().sort_index().to_dict() if len(episodes) else {},
        "new_device_rate": float(novelty.mean()), "physical_speed_over_200_kmh": int((speed > 200).sum()),
        "physical_speed_observations": len(speed), "label_delay_days": ((arrivals-ts).dt.total_seconds()/86400).value_counts().sort_index().to_dict(),
        "evaluation_windows": final, "monitoring_windows": monitoring}
    if config.scenario != "behavioral":
        stats["diagnostic"] = {"scenario": config.scenario, "severity": config.drift_severity,
            "mean_oracle_probability": float(truth.conditional_fraud_probability.mean()), "mean_drift_level": float(truth.drift_level.mean())}
    limitations = [f"{sum(w['insufficient_500'] for w in monitoring)} of {len(monitoring)} two-day monitoring windows have fewer than 500 events", "Synthetic data do not represent actual Cambodian banking transactions"]
    return {"structural_valid": True, "errors": [], "limitations": limitations, "statistics": stats}
