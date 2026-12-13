"""The API remains usable when research artifacts have not been installed."""

from fastapi.testclient import TestClient

from app.api import routes
from app.main import app


def test_missing_model_does_not_block_health_or_history(monkeypatch, tmp_path):
    from app.services.prediction_history import PredictionHistoryRepository

    repository = PredictionHistoryRepository(tmp_path / "history.db")
    monkeypatch.setattr(routes, "get_history_repository", lambda: repository)
    monkeypatch.setattr(routes, "_load_model_service", lambda: (_ for _ in ()).throw(FileNotFoundError()))
    payload = {"Time": 1, "Amount": 10, **{f"V{i}": 0 for i in range(1, 29)}}
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/api/v1/monitoring/summary").json()["total_predictions"] == 0
        assert client.get("/api/v1/alerts").json() == []
        for endpoint in ("predict", "explain"):
            response = client.post(f"/api/v1/{endpoint}", json=payload)
            assert response.status_code == 503
            assert response.json()["detail"] == "Fraud model artifacts are unavailable"
        assert client.get("/api/v1/replay/stream?limit=1").status_code == 503
        assert client.get("/api/v1/replay/0/explain").status_code == 503
        with client.websocket_connect("/api/v1/replay/ws") as websocket:
            websocket.send_json({"speed": 10, "model": "xgboost", "limit": 1})
            assert websocket.receive_json() == {"type": "error", "detail": "Fraud model artifacts are unavailable"}


def test_missing_replay_data_returns_503_before_stream(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "get_model_service", lambda: object())
    monkeypatch.setattr(routes, "TEST_PATH", tmp_path / "missing.parquet")
    with TestClient(app) as client:
        response = client.get("/api/v1/replay/stream?limit=1")
        assert response.status_code == 503
        assert response.json()["detail"] == "Replay data is unavailable"
