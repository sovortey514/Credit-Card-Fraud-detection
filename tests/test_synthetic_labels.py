import pandas as pd
import pytest

from src.fraud_detection.synthetic_labels import available_labels


def test_labels_require_prior_prediction_and_arrival():
    truth = pd.DataFrame({"transaction_id": ["a", "b", "c"], "is_fraud": [1, 0, 1],
                          "label_available_at": ["2025-01-02T00:00:00Z", "2025-01-04T00:00:00Z", "2025-01-02T00:00:00Z"]})
    decisions = pd.DataFrame({"transaction_id": ["a", "b", "c"], "predicted_at": ["2025-01-01T00:00:00Z", "2025-01-01T00:00:00Z", "2025-01-03T00:00:00Z"]})
    result = available_labels(truth, decisions, pd.Timestamp("2025-01-03T00:00:00Z"))
    assert result.transaction_id.tolist() == ["a"]
    with pytest.raises(ValueError, match="timezone-aware"):
        available_labels(truth, decisions, pd.Timestamp("2025-01-03"))
