"""Causal feature extraction and chronological development partitions.

The contract follows the provisional CSCCFD feature dictionary. State contains
observable events only and must be kept separate for each stream.
"""
from collections import defaultdict, deque
from datetime import timedelta
import math
from copy import deepcopy

import numpy as np
import pandas as pd

RAW = ("amount_usd", "currency", "channel", "merchant_category", "province", "entry_mode", "is_international")
DERIVED = ("transaction_hour", "day_of_week", "is_weekend", "is_night", "tx_count_10min", "tx_count_1h", "tx_count_24h", "avg_amount_7d", "avg_amount_7d_missing", "amount_ratio_7d", "amount_ratio_7d_missing", "time_since_last_tx", "time_since_last_tx_missing", "distance_from_last_tx", "distance_from_last_tx_missing", "new_device", "new_device_missing", "new_merchant", "card_history_empty", "merchant_tx_count_1h", "currency_changed", "currency_changed_missing")
FEATURES = RAW + DERIVED
PARTITIONS = (("train", 0, 90), ("selection", 90, 108), ("calibration", 108, 126), ("policy", 126, 144), ("evaluation", 144, 180))


def _distance(a, b):
    coords = (a.get("latitude"), a.get("longitude"), b.get("latitude"), b.get("longitude"))
    if any(pd.isna(x) or not np.isfinite(x) for x in coords):
        return np.nan
    lat1, lon1, lat2, lon2 = map(math.radians, coords)
    v = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 12742 * math.asin(math.sqrt(min(1, max(0, v))))


class CausalFeatureStream:
    """Process each event once in ascending (UTC time, transaction ID) order."""

    def __init__(self):
        self.cards = defaultdict(deque)
        self.merchants = defaultdict(deque)
        self.previous = {}
        self.devices = defaultdict(set)
        self.card_merchants = defaultdict(set)
        self.ids = set()
        self.last_key = None

    def checkpoint(self):
        """Return an isolated in-memory snapshot of observable state."""
        return deepcopy(self.__dict__)

    @classmethod
    def restore(cls, state):
        """Resume from a trusted snapshot produced by checkpoint()."""
        result = cls()
        if set(state) != set(result.__dict__):
            raise ValueError("Invalid feature state")
        result.__dict__ = deepcopy(state)
        return result

    def process(self, event):
        e = dict(event)
        required = set(RAW) | {"timestamp", "transaction_id", "card_id", "merchant_id"}
        if required - e.keys() or any(pd.isna(e[x]) for x in required):
            raise ValueError("Required observable transaction fields are missing")
        t = pd.Timestamp(e["timestamp"])
        if t.tzinfo is None:
            raise ValueError("Timestamp must be timezone-aware")
        t = t.tz_convert("UTC")
        key = (t, str(e["transaction_id"]))
        if key[1] in self.ids or (self.last_key is not None and key <= self.last_key):
            raise ValueError("Events must have unique IDs and arrive in chronological order")
        amount = float(e["amount_usd"])
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("amount_usd must be finite and positive")
        card, merchant = e["card_id"], e["merchant_id"]
        history, mh = self.cards[card], self.merchants[merchant]
        while history and history[0][0] < t - timedelta(days=7):
            history.popleft()
        while mh and mh[0] < t - timedelta(hours=1):
            mh.popleft()
        previous = self.previous.get(card)
        avg = sum(x[1] for x in history) / len(history) if history else np.nan
        elapsed = (t - previous[0]).total_seconds() if previous else np.nan
        distance = _distance(previous[1], e) if previous else np.nan
        device = e.get("device_id")
        device_missing = pd.isna(device)
        local = t.tz_convert("Asia/Phnom_Penh")
        boundary_10m, boundary_1h, boundary_24h = (t - timedelta(minutes=10), t - timedelta(hours=1), t - timedelta(days=1))
        out = {name: e[name] for name in RAW}
        out.update(transaction_hour=local.hour, day_of_week=local.dayofweek,
                   is_weekend=int(local.dayofweek >= 5), is_night=int(local.hour >= 22 or local.hour < 6),
                   tx_count_10min=sum(x[0] >= boundary_10m for x in history),
                   tx_count_1h=sum(x[0] >= boundary_1h for x in history),
                   tx_count_24h=sum(x[0] >= boundary_24h for x in history),
                   avg_amount_7d=avg, avg_amount_7d_missing=int(pd.isna(avg)),
                   amount_ratio_7d=amount/avg if not pd.isna(avg) and avg > 0 else np.nan,
                   amount_ratio_7d_missing=int(pd.isna(avg) or avg <= 0),
                   time_since_last_tx=elapsed, time_since_last_tx_missing=int(pd.isna(elapsed)),
                   distance_from_last_tx=distance, distance_from_last_tx_missing=int(pd.isna(distance)),
                   new_device=np.nan if device_missing else int(device not in self.devices[card]),
                   new_device_missing=int(device_missing), new_merchant=int(merchant not in self.card_merchants[card]),
                   card_history_empty=int(previous is None), merchant_tx_count_1h=len(mh),
                   currency_changed=int(e["currency"] != previous[1]["currency"]) if previous else np.nan,
                   currency_changed_missing=int(previous is None))
        history.append((t, amount))
        mh.append(t)
        self.previous[card] = (t, {k: e.get(k) for k in ("latitude", "longitude", "currency")})
        if not device_missing:
            self.devices[card].add(device)
        self.card_merchants[card].add(merchant)
        self.ids.add(key[1])
        self.last_key = key
        return out


def build_features(events):
    """Sort offline events by the shared arrival rule and return aligned features."""
    frame = events.copy()
    if not frame.index.is_unique:
        raise ValueError("Event index must be unique for feature alignment")
    frame["_time"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    if frame["transaction_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs")
    frame = frame.sort_values(["_time", "transaction_id"], kind="stable")
    stream = CausalFeatureStream()
    rows = [stream.process(row) for row in frame.drop(columns="_time").to_dict("records")]
    return pd.DataFrame(rows, index=frame.index, columns=FEATURES).reindex(events.index)


def chronological_partitions(events, origin="2025-01-01T00:00:00Z"):
    """Return disjoint half-open partitions; reject records outside the horizon."""
    times = pd.to_datetime(events.timestamp, utc=True, errors="raise")
    start = pd.Timestamp(origin)
    if start.tzinfo is None:
        raise ValueError("Origin must be timezone-aware")
    days = (times - start).dt.total_seconds() / 86400
    if days.isna().any() or ((days < 0) | (days >= 180)).any():
        raise ValueError("Events must lie within the 180-day horizon")
    return {name: events.loc[(days >= lo) & (days < hi)].copy() for name, lo, hi in PARTITIONS}


def eligible_labels(events, truth, cutoff):
    """Join only pre-cutoff events whose labels arrived by the fitting cutoff."""
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("Cutoff must be timezone-aware")
    joined = events.merge(truth[["transaction_id", "is_fraud", "label_available_at"]], on="transaction_id", how="left", validate="one_to_one")
    event_time = pd.to_datetime(joined.timestamp, utc=True, errors="raise")
    arrival = pd.to_datetime(joined.label_available_at, utc=True, errors="raise")
    if event_time.isna().any() or ((arrival < event_time) & arrival.notna()).any():
        raise ValueError("Invalid event or label availability time")
    return joined.loc[(event_time < cutoff) & (arrival <= cutoff) & joined.is_fraud.notna()].copy()


def fit_fold_preprocessor(train_features):
    """Fit missing-value and category handling exclusively on the supplied fold."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    if set(train_features.columns) != set(FEATURES):
        raise ValueError("Feature columns do not match the approved contract")
    categorical = ["currency", "channel", "merchant_category", "province", "entry_mode"]
    numeric = [name for name in FEATURES if name not in categorical]
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True), OneHotEncoder(handle_unknown="ignore")), categorical),
    ])
    return transformer.fit(train_features.loc[:, FEATURES])


def prepare_development_fold(events, truth, origin="2025-01-01T00:00:00Z"):
    """Build all causal features and fit preprocessing on eligible day 0–90 rows.

    Labels for each later stage are made available only at its registered end.
    Evaluation truth is intentionally not returned by this development caller.
    """
    if not events.index.is_unique:
        raise ValueError("Event index must be unique")
    parts = chronological_partitions(events, origin)
    features = build_features(events)
    start = pd.Timestamp(origin)
    cutoffs = {"train": 108, "selection": 108, "calibration": 126, "policy": 144}
    eligible = {}
    for name, day in cutoffs.items():
        eligible[name] = eligible_labels(parts[name], truth, start + timedelta(days=day))
    train_ids = set(eligible["train"].transaction_id)
    train_mask = parts["train"].transaction_id.isin(train_ids)
    training_rows = parts["train"].index[train_mask]
    if len(training_rows) == 0:
        raise ValueError("No eligible training labels at day 108")
    return {"partitions": parts, "features": features, "eligible": eligible,
            "preprocessor": fit_fold_preprocessor(features.loc[training_rows])}
