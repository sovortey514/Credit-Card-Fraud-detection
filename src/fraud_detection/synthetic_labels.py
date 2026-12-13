"""Decision-time access to simulated labels, independent of model training."""

from __future__ import annotations

import pandas as pd


def available_labels(truth: pd.DataFrame, decisions: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Return only labels that arrived by as_of after their own prediction.

    Decisions require transaction_id and predicted_at. Truth may include future
    labels and must remain in a privileged store outside model inputs.
    """
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    if truth.transaction_id.duplicated().any() or decisions.transaction_id.duplicated().any():
        raise ValueError("transaction IDs must be unique")
    joined = truth.merge(decisions[["transaction_id", "predicted_at"]], on="transaction_id", how="inner", validate="one_to_one")
    arrived = pd.to_datetime(joined.label_available_at, utc=True, errors="raise")
    predicted = pd.to_datetime(joined.predicted_at, utc=True, errors="raise")
    return joined.loc[arrived.notna() & predicted.notna() & (arrived <= cutoff) & (predicted < cutoff)].copy()
