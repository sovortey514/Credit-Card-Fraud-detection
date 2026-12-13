"""Causal, descriptive validation of a synthetic transaction stream."""

import numpy as np
import pandas as pd


RAW_PREDICTIVE_ATTRIBUTES = frozenset({
    "amount_usd", "currency", "channel", "merchant_category", "province", "entry_mode", "is_international",
})
HISTORICAL_JOIN_IDENTIFIERS = frozenset({"transaction_id", "customer_id", "card_id", "merchant_id", "device_id"})
HIDDEN_GROUND_TRUTH = frozenset({"is_fraud", "fraud_type", "drift_regime", "label_available_at", "generator_seed", "scenario_id", "episode_id", "episode_start", "episode_end", "conditional_fraud_probability", "drift_level"})
APPROVED_ENGINEERED_FEATURES = frozenset({
    "transaction_hour", "day_of_week", "is_weekend", "is_night", "tx_count_10min", "tx_count_1h",
    "tx_count_24h", "avg_amount_7d", "amount_ratio_7d", "time_since_last_tx", "distance_from_last_tx",
    "new_device", "new_merchant", "merchant_tx_count_1h", "currency_changed",
    "avg_amount_7d_missing", "amount_ratio_7d_missing", "time_since_last_tx_missing",
    "distance_from_last_tx_missing", "new_device_missing", "card_history_empty", "currency_changed_missing",
})
PREDICTIVE_INPUTS = RAW_PREDICTIVE_ATTRIBUTES | APPROVED_ENGINEERED_FEATURES


def validate_predictive_columns(columns) -> None:
    """Reject raw identifiers, hidden truth and unknown fields at a model boundary."""
    extra = set(columns) - PREDICTIVE_INPUTS
    if extra:
        raise ValueError(f"Unapproved predictive columns: {sorted(extra)}")


def episode_summary(events: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Describe labeled clusters without using episode metadata as model inputs."""
    joined = events.merge(truth, on="transaction_id", validate="one_to_one")
    if len(joined) != len(events) or len(joined) != len(truth):
        raise ValueError("events and truth must have matching transaction IDs")
    joined["_time"] = pd.to_datetime(joined.timestamp, utc=True)
    rows = []
    for episode_id, group in joined.dropna(subset=["episode_id"]).groupby("episode_id"):
        group = group.sort_values(["_time", "transaction_id"], kind="stable")
        if (not group.is_fraud.all() or group.card_id.nunique() != 1 or group.customer_id.nunique() != 1
                or group.fraud_type.nunique() != 1 or group.episode_start.nunique() != 1 or group.episode_end.nunique() != 1):
            raise ValueError(f"Inconsistent episode: {episode_id}")
        start = pd.to_datetime(group.episode_start.iloc[0], utc=True)
        end = pd.to_datetime(group.episode_end.iloc[0], utc=True)
        if group._time.iloc[0] != start or group._time.iloc[-1] != end:
            raise ValueError(f"Episode boundaries do not match events: {episode_id}")
        rows.append({"episode_id": episode_id, "fraud_type": group.fraud_type.iloc[0],
                     "transactions": len(group), "median_amount_usd": float(group.amount_usd.median()),
                     "interval_seconds": group._time.diff().dt.total_seconds().dropna().tolist()})
    return pd.DataFrame(rows, columns=["episode_id", "fraud_type", "transactions", "median_amount_usd", "interval_seconds"])


def causal_history(events: pd.DataFrame) -> pd.DataFrame:
    """Compute prior-card counts and previous-event distance, preserving row order."""
    frame = events.copy()
    frame["_order"] = np.arange(len(frame))
    frame["_time"] = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    frame = frame.sort_values(["_time", "transaction_id"], kind="stable")
    frame["_nonphysical"] = False
    if frame.transaction_id.duplicated().any():
        raise ValueError("transaction IDs must be unique")
    counts, elapsed, distances = {}, {}, {}
    from collections import deque
    history = {}
    for index, row in frame.iterrows():
        time = row["_time"]
        card = row["card_id"]
        previous, window = history.get(card, (None, deque()))
        while window and (time - window[0]).total_seconds() > 3600:
            window.popleft()
        counts[index] = len(window)
        if previous is None:
            elapsed[index], distances[index] = np.nan, np.nan
        else:
            elapsed[index] = (time - previous[0]).total_seconds()
            coordinates = (previous[1], previous[2], row.latitude, row.longitude)
            if any(pd.isna(value) or not np.isfinite(value) for value in coordinates):
                distances[index] = np.nan
            else:
                lat1, lon1, lat2, lon2 = map(np.radians, coordinates)
                a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
                distances[index] = 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        window.append(time)
        history[card] = ((time, row.latitude, row.longitude, row.channel if "channel" in row else None), window)
        # Physical speed is only meaningful when both observations are POS/ATM.
        if previous is not None and (previous[3] not in ("POS", "ATM") or row.get("channel") not in ("POS", "ATM")):
            distances_for_speed = False
        else:
            distances_for_speed = True
        if not distances_for_speed:
            frame.at[index, "_nonphysical"] = True
    frame["prior_count_1h"] = pd.Series(counts)
    frame["seconds_since_previous"] = pd.Series(elapsed)
    frame["distance_from_previous_km"] = pd.Series(distances)
    # Zero-time ties do not imply infinite measurable speed; report missing.
    frame["speed_from_previous_kmh"] = np.where(
        (frame.seconds_since_previous > 0) & ~frame["_nonphysical"],
        frame.distance_from_previous_km * 3600 / frame.seconds_since_previous,
        np.nan,
    )
    return frame.sort_values("_order").drop(columns=["_time", "_order", "_nonphysical"], errors="ignore").reset_index(drop=True)


def causal_device_novelty(events: pd.DataFrame) -> pd.Series:
    """Whether the device has been seen on this card, strictly before this event."""
    frame = events.reset_index(drop=True).copy()
    frame["_order"] = np.arange(len(frame))
    frame["_time"] = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    if frame.transaction_id.duplicated().any():
        raise ValueError("transaction IDs must be unique")
    frame = frame.sort_values(["_time", "transaction_id"], kind="stable")
    seen = {}
    result = {}
    for _, row in frame.iterrows():
        device, card = row.device_id, row.card_id
        if pd.isna(device):
            result[row["_order"]] = pd.NA
            continue
        devices = seen.setdefault(card, set())
        result[row["_order"]] = device not in devices
        devices.add(device)
    return pd.Series(result, dtype="boolean").sort_index().reset_index(drop=True)
