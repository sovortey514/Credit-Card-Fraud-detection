"""Provisional CSCCFD development generator; not a real banking dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    transactions: int = 10_000
    cardholders: int = 50
    merchants: int = 50
    days: int = 180
    fraud_probability: float = 0.02
    seed: int = 42
    khr_per_usd: int = 4_000
    label_delay_days: tuple[int, ...] = (1, 3, 7)
    label_delay_probabilities: tuple[float, ...] = (0.5, 0.3, 0.2)
    profile_spending_sigma: float = 0.8
    profile_frequency_sigma: float = 1.0
    preference_probability: float = 0.75
    travel_probability: float = 0.08
    new_device_probability: float = 0.04
    high_value_probability: float = 0.03
    rapid_probability: float = 0.05
    fraud_intensity: float = 0.7
    fraud_mixture: tuple[float, ...] = (0.25, 0.20, 0.15, 0.15, 0.15, 0.10)
    cluster_size: int = 3
    cluster_interval_seconds: int = 30
    scenario: str = "behavioral"
    drift_severity: float = 0.5
    diagnostic_baseline_probability: float = 0.02
    physical_consistency_strength: float = 0.85

    def validate(self) -> None:
        if not np.isfinite(self.physical_consistency_strength) or not 0 <= self.physical_consistency_strength <= 1:
            raise ValueError("Physical consistency strength must be between zero and one")
        if not np.isfinite(self.diagnostic_baseline_probability) or not 0 < self.diagnostic_baseline_probability < 1:
            raise ValueError("Diagnostic baseline probability must be strictly between zero and one")
        if self.scenario not in {"behavioral", "S0", "S1", "S2", "S3", "S4"}:
            raise ValueError("Unknown synthetic scenario")
        if not np.isfinite(self.drift_severity) or not 0 <= self.drift_severity <= 1:
            raise ValueError("Drift severity must be between zero and one")
        if self.scenario != "behavioral" and self.days != 180:
            raise ValueError("Controlled scenarios require the 180-day research horizon")
        if self.seed in {101, 202, 303, 404, 505}:
            raise ValueError("Reserved final evaluation seeds cannot be used in the development prototype")
        if self.cluster_size < 2 or self.cluster_interval_seconds < 1:
            raise ValueError("Cluster size must be at least two and interval positive")
        if min(self.transactions, self.cardholders, self.merchants, self.days, self.khr_per_usd) < 1:
            raise ValueError("Counts, duration and exchange rate must be positive")
        if not 0 <= self.fraud_probability <= 1 or self.seed < 0:
            raise ValueError("Invalid fraud probability or seed")
        if (not 0 <= self.fraud_intensity <= 1 or len(self.fraud_mixture) != 6 or
                any(not np.isfinite(p) or p < 0 for p in self.fraud_mixture) or
                not np.isclose(sum(self.fraud_mixture), 1.0)):
            raise ValueError("Invalid fraud intensity or mechanism mixture")
        if (self.profile_spending_sigma < 0 or self.profile_frequency_sigma < 0 or
            any(not 0 <= p <= 1 for p in (self.preference_probability, self.travel_probability,
                self.new_device_probability, self.high_value_probability, self.rapid_probability))):
            raise ValueError("Invalid behavior distribution parameters")
        if (not self.label_delay_days or len(self.label_delay_days) != len(self.label_delay_probabilities)
                or any(not isinstance(day, int) or day < 0 for day in self.label_delay_days)
                or any(not np.isfinite(p) or p < 0 for p in self.label_delay_probabilities)
                or not np.isclose(sum(self.label_delay_probabilities), 1.0)):
            raise ValueError("Label delays require nonnegative integer days and probabilities summing to one")


LOCATIONS = (("PHNOM_PENH", 11.5564, 104.9282), ("SIEM_REAP", 13.3671, 103.8448),
             ("BATTAMBANG", 13.0957, 103.2022), ("KAMPOT", 10.6093, 104.1815))
CHANNELS = ("POS", "E_COMMERCE", "ATM")
CATEGORIES = ("grocery", "retail", "dining", "travel", "digital", "fuel", "other")


def _device_id(seed: int, purpose: str, index: int) -> str:
    """Opaque deterministic token; the namespace does not encode device novelty."""
    digest = hashlib.sha256(f"{seed}:{purpose}:{index}".encode()).hexdigest()[:24]
    return f"dev-{digest}"


def create_profiles(config: SyntheticConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create reproducible hypothetical profiles; all parameters are assumptions."""
    config.validate()
    rng = np.random.default_rng(np.random.SeedSequence(config.seed).spawn(5)[0])
    merchant_ids = [f"merchant-{i:06d}" for i in range(config.merchants)]
    merchant_channels = [CHANNELS[i % len(CHANNELS)] for i in range(config.merchants)]
    merchants = pd.DataFrame({"merchant_id": merchant_ids,
        "merchant_category": ["cash_withdrawal" if channel == "ATM" else rng.choice(CATEGORIES) for channel in merchant_channels],
        "location_index": rng.integers(0, len(LOCATIONS), config.merchants),
        "typical_amount_usd": rng.lognormal(3, 0.5, config.merchants),
        "supported_channels": [(channel,) for channel in merchant_channels],
        "supported_currencies": [("USD", "KHR") if i % 2 == 0 else ("USD",) for i in range(config.merchants)]})
    count = config.cardholders
    customers = pd.DataFrame({"customer_id": [f"customer-{i:06d}" for i in range(count)],
        "card_id": [f"card-{i:06d}" for i in range(count)],
        "home_location_index": rng.integers(0, len(LOCATIONS), count),
        "typical_amount_usd": rng.lognormal(3, config.profile_spending_sigma, count),
        "frequency_weight": rng.lognormal(0, config.profile_frequency_sigma, count),
        "preferred_channel": rng.choice(CHANNELS, count),
        "preferred_category": rng.choice(CATEGORIES, count),
        "preferred_merchant": rng.choice(merchant_ids, count),
        "preferred_hour": rng.integers(8, 23, count), "preferred_currency": rng.choice(["USD", "KHR"], count),
        "known_device": [_device_id(config.seed, "known", i) for i in range(count)],
        "travel_probability": rng.uniform(0, min(1, 2 * config.travel_probability), count),
        "new_device_probability": rng.uniform(0, min(1, 2 * config.new_device_probability), count)})
    # Preferred category is tied to the preferred merchant's category.
    categories = merchants.set_index("merchant_id").merchant_category
    customers["preferred_category"] = customers.preferred_merchant.map(categories)
    customers["preferred_channel"] = customers.preferred_merchant.map(
        merchants.set_index("merchant_id").supported_channels.map(lambda channels: channels[0]))
    return customers, merchants


def generate(config: SyntheticConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Generate paired S0 events and hidden truth; not suitable for final experiments."""
    config.validate()
    profile, arrival, attributes, labels, delays = [
        np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(5)
    ]
    n = config.transactions
    profiles, merchant_profiles = create_profiles(config)
    weights = profiles.frequency_weight.to_numpy()
    customers = arrival.choice(config.cardholders, size=n, p=weights / weights.sum())
    chosen = profiles.iloc[customers].reset_index(drop=True)
    preferred_merchants = chosen.preferred_merchant.str.removeprefix("merchant-").astype(int).to_numpy()
    merchant = np.where(attributes.random(n) < config.preference_probability, preferred_merchants,
                        attributes.integers(0, config.merchants, n))
    selected_merchant = merchant_profiles.iloc[merchant].reset_index(drop=True)
    day = arrival.integers(0, config.days, n)
    hour = (chosen.preferred_hour.to_numpy() + arrival.normal(0, 4, n)) % 24
    seconds = day * 86400 + ((hour - 7) % 24) * 3600
    # A small, independently sampled fraction of events follow a prior event for the same card.
    previous = {}
    for index in range(n):
        key = int(customers[index])
        if key in previous and arrival.random() < config.rapid_probability:
            seconds[index] = min(config.days * 86400 - 0.001, seconds[previous[key]] + float(arrival.uniform(1, 600)))
        previous[key] = index
    order = np.argsort(seconds, kind="stable")
    customers, merchant, seconds = customers[order], merchant[order], seconds[order]
    chosen = profiles.iloc[customers].reset_index(drop=True)
    selected_merchant = merchant_profiles.iloc[merchant].reset_index(drop=True)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(seconds=float(value)) for value in seconds]
    channel = np.where(attributes.random(n) < config.preference_probability, chosen.preferred_channel,
                       attributes.choice(CHANNELS, n))
    channel = np.where(merchant == chosen.preferred_merchant.str.removeprefix("merchant-").astype(int).to_numpy(),
                       chosen.preferred_channel, channel)
    currency = np.where(attributes.random(n) < config.preference_probability, chosen.preferred_currency,
                        attributes.choice(["USD", "KHR"], n))
    base = np.sqrt(chosen.typical_amount_usd.to_numpy() * selected_merchant.typical_amount_usd.to_numpy())
    amounts = np.maximum(0.01, np.round(base * attributes.lognormal(0, 0.65, n) *
                           np.where(attributes.random(n) < config.high_value_probability, 5, 1), 2))
    original = np.where(currency == "KHR", np.round(amounts * config.khr_per_usd), amounts)
    usd = np.where(currency == "KHR", original / config.khr_per_usd, original)
    categories = selected_merchant.merchant_category.to_numpy()
    categories = np.where(channel == "ATM", "cash_withdrawal", categories)
    entry = np.where(channel == "ATM", "ATM", np.where(channel == "E_COMMERCE", "ONLINE", "CHIP"))
    fraud = labels.random(n) < config.fraud_probability
    fraud_type = labels.choice(["CARD_TESTING", "HIGH_VALUE", "DEVICE_ANOMALY", "GEO_ANOMALY", "VELOCITY", "E_COMMERCE"], n, p=config.fraud_mixture)
    label_days = delays.choice(config.label_delay_days, n, p=config.label_delay_probabilities)
    ids = [f"tx-{i:08d}" for i in range(n)]
    travel = attributes.random(n) < chosen.travel_probability.to_numpy()
    location = np.where(travel, selected_merchant.location_index.to_numpy(), chosen.home_location_index.to_numpy())
    device = [_device_id(config.seed, "new", i) if is_new else known for i, (is_new, known) in
              enumerate(zip(attributes.random(n) < chosen.new_device_probability.to_numpy(), chosen.known_device))]
    events = pd.DataFrame({"transaction_id": ids, "timestamp": [t.isoformat(timespec="microseconds") for t in times],
        "customer_id": [f"customer-{i:06d}" for i in customers], "card_id": [f"card-{i:06d}" for i in customers],
        "merchant_id": [f"merchant-{i:06d}" for i in merchant], "merchant_category": categories,
        "amount": original, "currency": currency, "amount_usd": usd, "channel": channel,
        "province": [LOCATIONS[i][0] for i in location], "latitude": [LOCATIONS[i][1] for i in location],
        "longitude": [LOCATIONS[i][2] for i in location],
        "device_id": device, "entry_mode": entry, "is_international": False})
    # Fraud events replace selected baseline rows; non-targeted events remain legitimate.
    # Consecutive selected events of each cluster type form same-card episodes of 2–4.
    cluster_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 9127]))
    episodes = [None] * n
    episode_bounds = {}
    for kind in ("CARD_TESTING", "VELOCITY"):
        indices = np.flatnonzero(fraud & (fraud_type == kind))
        for offset in range(0, len(indices), config.cluster_size):
            group = indices[offset:offset + config.cluster_size]
            if len(group) < 2 or cluster_rng.random() >= config.fraud_intensity:
                continue
            anchor = int(group[0])
            offsets = np.concatenate(([0.0], np.cumsum(cluster_rng.uniform(1, 2 * config.cluster_interval_seconds, len(group) - 1))))
            anchor_time = min(pd.Timestamp(events.at[anchor, "timestamp"]).to_pydatetime(),
                              start + timedelta(days=config.days, seconds=-float(offsets[-1]) - 0.001))
            events.at[anchor, "timestamp"] = anchor_time.isoformat(timespec="microseconds")
            episode_id = f"{kind}-{anchor}"
            for idx in group:
                episodes[idx] = episode_id
            episode_bounds[episode_id] = (anchor_time.isoformat(timespec="microseconds"), (anchor_time + timedelta(seconds=float(offsets[-1]))).isoformat(timespec="microseconds"))
            for position, idx in enumerate(group[1:], 1):
                events.at[idx, "customer_id"] = events.at[anchor, "customer_id"]
                events.at[idx, "card_id"] = events.at[anchor, "card_id"]
                events.at[idx, "timestamp"] = (anchor_time + timedelta(seconds=float(offsets[position]))).isoformat(timespec="microseconds")
        if kind == "CARD_TESTING":
            selected = indices[cluster_rng.random(len(indices)) < config.fraud_intensity]
            events.loc[selected, "amount_usd"] = np.round(cluster_rng.uniform(0.1, 5, len(selected)), 2)
    high = np.flatnonzero(fraud & (fraud_type == "HIGH_VALUE"))
    high = high[cluster_rng.random(len(high)) < config.fraud_intensity]
    events.loc[high, "amount_usd"] *= 4.0
    for kind in ("DEVICE_ANOMALY", "E_COMMERCE"):
        indices = np.flatnonzero(fraud & (fraud_type == kind))
        selected = indices[cluster_rng.random(len(indices)) < config.fraud_intensity]
        for idx in selected:
            events.at[idx, "device_id"] = _device_id(config.seed, "fraud-device", int(idx))
        if kind == "E_COMMERCE":
            events.loc[selected, "channel"] = "E_COMMERCE"
            events.loc[selected, "entry_mode"] = "ONLINE"
            events.loc[selected, "merchant_category"] = selected_merchant.iloc[selected].merchant_category.to_numpy()
    geo = np.flatnonzero(fraud & (fraud_type == "GEO_ANOMALY"))
    geo = geo[cluster_rng.random(len(geo)) < config.fraud_intensity]
    for idx in geo:
        loc = int(selected_merchant.iloc[idx].location_index)
        events.loc[idx, ["province", "latitude", "longitude"]] = LOCATIONS[loc]
    # Enforce structural compatibility after all fraud transformations.
    compatible = {channel_name: merchant_profiles[merchant_profiles.supported_channels.map(lambda values: channel_name in values)] for channel_name in CHANNELS}
    merchant_indices = events.merchant_id.str.removeprefix("merchant-").astype(int).to_numpy()
    channel_values = events.channel.to_numpy(copy=True)
    for channel_name in CHANNELS:
        mask = channel_values == channel_name
        matches = compatible[channel_name]
        if matches.empty:
            channel_values[mask] = [merchant_profiles.iloc[i].supported_channels[0] for i in merchant_indices[mask]]
            continue
        allowed = matches.index.to_numpy()
        mismatch = mask & ~np.isin(merchant_indices, allowed)
        merchant_indices[mismatch] = allowed[merchant_indices[mismatch] % len(allowed)]
    selected = merchant_profiles.iloc[merchant_indices].reset_index(drop=True)
    events["merchant_id"] = selected.merchant_id
    events["channel"] = channel_values
    unsupported = [currency not in supported for currency, supported in zip(events.currency, selected.supported_currencies)]
    events.loc[unsupported, "currency"] = "USD"
    events["merchant_category"] = selected.merchant_category
    events["entry_mode"] = events.channel.map({"ATM": "ATM", "POS": "CHIP", "E_COMMERCE": "ONLINE"})
    physical = events.channel.isin(["POS", "ATM"]).to_numpy()
    for column, offset in (("province", 0), ("latitude", 1), ("longitude", 2)):
        locations = [LOCATIONS[int(i)][offset] for i in selected.location_index]
        events.loc[physical, column] = np.asarray(locations)[physical]
    # Geographic anomalies use the preceding event's location, not the home city.
    # Cold starts and unavailable alternative outlets retain their original location.
    # The same structural rules apply to each changed event regardless of its label.
    geo_candidates = set(int(i) for i in geo)
    last_location = {}
    chronological_indices = events.sort_values(["timestamp", "transaction_id"], kind="stable").index
    for idx in chronological_indices:
        card = events.at[idx, "card_id"]
        previous_province = last_location.get(card)
        if idx in geo_candidates and previous_province is not None:
            candidates = compatible[events.at[idx, "channel"]]
            alternatives = candidates[candidates.location_index.map(lambda value: LOCATIONS[int(value)][0] != previous_province)]
            if not alternatives.empty:
                outlet = alternatives.iloc[int(cluster_rng.integers(len(alternatives)))]
                events.at[idx, "merchant_id"] = outlet.merchant_id
                events.at[idx, "merchant_category"] = outlet.merchant_category
                if events.at[idx, "currency"] not in outlet.supported_currencies:
                    events.at[idx, "currency"] = outlet.supported_currencies[0]
                events.loc[idx, ["province", "latitude", "longitude"]] = LOCATIONS[int(outlet.location_index)]
        last_location[card] = events.at[idx, "province"]
    # Label-independent soft preference for physically plausible outlet transitions.
    # Some implausible observations remain possible for both classes; this is not a fraud rule.
    import math
    consistency_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 64029]))
    outlets = {(channel_name, province): group for channel_name in CHANNELS for province in (x[0] for x in LOCATIONS)
               if not (group := compatible[channel_name][compatible[channel_name].location_index.map(lambda value: LOCATIONS[int(value)][0] == province)]).empty}
    last_observation = {}
    for idx in chronological_indices:
        card, channel_name = events.at[idx, "card_id"], events.at[idx, "channel"]
        timestamp = datetime.fromisoformat(events.at[idx, "timestamp"])
        previous = last_observation.get(card)
        if previous is not None and channel_name in ("POS", "ATM") and previous[1] in ("POS", "ATM"):
            elapsed = (timestamp - previous[0]).total_seconds()
            if elapsed > 0:
                lat1, lon1, lat2, lon2 = map(math.radians, (previous[3], previous[4], events.at[idx, "latitude"], events.at[idx, "longitude"]))
                a = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
                speed = 12742 * math.asin(math.sqrt(min(1, max(0, a)))) * 3600 / elapsed
                probability = config.physical_consistency_strength * (1 - math.exp(-speed / 250))
                candidates = outlets.get((channel_name, previous[2]))
                if candidates is not None and consistency_rng.random() < probability:
                    outlet = candidates.iloc[int(consistency_rng.integers(len(candidates)))]
                    events.at[idx, "merchant_id"] = outlet.merchant_id
                    events.at[idx, "merchant_category"] = outlet.merchant_category
                    if events.at[idx, "currency"] not in outlet.supported_currencies:
                        events.at[idx, "currency"] = outlet.supported_currencies[0]
                    events.loc[idx, ["province", "latitude", "longitude"]] = LOCATIONS[int(outlet.location_index)]
        last_observation[card] = (timestamp, channel_name, events.at[idx, "province"], events.at[idx, "latitude"], events.at[idx, "longitude"])
    events["amount"] = np.where(events.currency == "KHR", np.round(events.amount_usd * config.khr_per_usd), np.round(events.amount_usd, 2))
    events["amount_usd"] = np.where(events.currency == "KHR", events.amount / config.khr_per_usd, events.amount)
    truth = pd.DataFrame({"transaction_id": ids, "is_fraud": fraud,
        "fraud_type": np.where(fraud, fraud_type, "NONE"), "drift_regime": "S0",
        "label_available_at": [(pd.Timestamp(t) + timedelta(days=int(d))).isoformat(timespec="microseconds") for t, d in zip(events.timestamp, label_days)],
        "generator_seed": config.seed, "scenario_id": "S0-prototype", "episode_id": episodes,
        "episode_start": [episode_bounds[x][0] if x else None for x in episodes],
        "episode_end": [episode_bounds[x][1] if x else None for x in episodes]})
    ordering = events.sort_values(["timestamp", "transaction_id"], kind="stable").index
    events = events.loc[ordering].reset_index(drop=True)
    truth = truth.loc[ordering].reset_index(drop=True)
    manifest = {"version": "CSCCFD-prototype-0.2", "purpose": "development only", "scenario": "S0-prototype",
        "limitations": ["No empirical Cambodian banking representativeness", "Fraud mechanisms are provisional and drift is not simulated", "Not for final research evaluation"],
        "config": asdict(config), "timezone": "Asia/Phnom_Penh", "timestamps": "UTC", "fraud_count": int(fraud.sum()),
        "rng_streams": ["profile", "arrival", "attributes", "labels", "delays"],
        "behavior_assumptions": "Fraud replaces baseline rows; intensity probability modifies behavior; card testing uses USD 0.10–5, high value multiplies by 4; cluster gaps are uniform from 1 to twice cluster_interval_seconds and cluster size is configured. Velocity retains baseline amount distribution. A label-independent physical outlet correction is applied with probability strength*(1-exp(-speed_kmh/250)); zero-time and online pairs are excluded. Synthetic assumptions only.",
        "fraud_type_counts": truth.fraud_type.value_counts().to_dict()}
    if config.scenario != "behavioral":
        from .synthetic_drift import apply_controlled_scenario
        events, truth, manifest = apply_controlled_scenario(events, truth, manifest, config)
    return events, truth, manifest


def write_dataset(config: SyntheticConfig, output: Path) -> None:
    """Write only to a new directory to avoid overwriting existing research data."""
    import platform
    import pyarrow
    from .synthetic_dataset_validation import validate_dataset
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    events, truth, manifest = generate(config)
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    for col in ("label_available_at", "episode_start", "episode_end"):
        truth[col] = pd.to_datetime(truth[col], utc=True)
    report = validate_dataset(events, truth, config)
    if not report["structural_valid"]:
        raise ValueError(f"Dataset validation failed: {report['errors']}")
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in (("transactions.parquet", events), ("ground_truth.parquet", truth)):
        path = output / name
        frame.to_parquet(path, engine="pyarrow", index=False)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path, engine="pyarrow"), check_dtype=True)
        manifest.setdefault("sha256", {})[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    persisted_events = pd.read_parquet(output / "transactions.parquet", engine="pyarrow")
    persisted_truth = pd.read_parquet(output / "ground_truth.parquet", engine="pyarrow")
    report = validate_dataset(persisted_events, persisted_truth, config)
    if not report["structural_valid"]:
        raise ValueError(f"Persisted dataset validation failed: {report['errors']}")
    report_path = output / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["sha256"]["validation_report.json"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    manifest.update({"dataset_version": "CSCCFD-v1.0-development", "schema_version": "1.0",
        "generation_mode": "behavioral" if config.scenario == "behavioral" else "controlled_diagnostic",
        "seed": config.seed, "transaction_count": len(events), "validation_status": "passed",
        "dependencies": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
        "timestamp_storage": "UTC timezone-aware; microsecond precision"})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
