"""Durable, privacy-conscious prediction history for the FastAPI service."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = Path(os.getenv("PREDICTION_HISTORY_PATH", str(ROOT / "data" / "prediction_history.db")))


class MySQLConnection:
    def __enter__(self):
        import mysql.connector
        self.connection = mysql.connector.connect(host=os.getenv("MYSQL_HOST", "localhost"), port=int(os.getenv("MYSQL_PORT", "3306")), user=os.getenv("MYSQL_USER", "root"), password=os.getenv("MYSQL_PASSWORD", ""), database=os.getenv("MYSQL_DATABASE", "fraud_detection"))
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.connection.rollback() if exc_type else self.connection.commit()
        finally:
            self.connection.close()

    def execute(self, sql, values=()):
        cursor = self.connection.cursor(dictionary=True, buffered=True)
        cursor.execute(sql.replace("?", "%s"), values)
        return cursor


class PredictionHistoryRepository:
    """Persist prediction metadata without storing raw PCA payloads."""

    def __init__(self, path: Path | None = None) -> None:
        self.mysql = path is None and os.getenv("PREDICTION_HISTORY_BACKEND", "sqlite").lower() == "mysql"
        path = path or DEFAULT_PATH
        self.path = Path(path)
        if not self.mysql:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        if self.mysql:
            return MySQLConnection()
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        if self.mysql:
            with self._connect() as connection:
                connection.execute("""CREATE TABLE IF NOT EXISTS prediction_history (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY, request_id VARCHAR(255) NOT NULL,
                    source VARCHAR(255) NOT NULL, context_id VARCHAR(255), transaction_time DOUBLE NOT NULL,
                    amount_hash CHAR(64) NOT NULL, model VARCHAR(255) NOT NULL, model_version VARCHAR(255) NOT NULL,
                    feature_version VARCHAR(255) NOT NULL, probability DOUBLE NOT NULL, threshold DOUBLE NOT NULL,
                    is_fraud INTEGER NOT NULL, latency_ms DOUBLE NOT NULL, created_at VARCHAR(40) NOT NULL,
                    route VARCHAR(32) NOT NULL, triggered_rules LONGTEXT NOT NULL, top_contributions LONGTEXT NOT NULL,
                    INDEX idx_prediction_created (created_at), INDEX idx_prediction_model (model), INDEX idx_prediction_request (request_id)
                ) ENGINE=InnoDB""")
                connection.execute("""CREATE TABLE IF NOT EXISTS analyst_dispositions (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY, request_id VARCHAR(255) NOT NULL,
                    disposition VARCHAR(32) NOT NULL, reviewer_id VARCHAR(255) NOT NULL,
                    notes TEXT NOT NULL, created_at VARCHAR(40) NOT NULL,
                    INDEX idx_disposition_request (request_id, id)
                ) ENGINE=InnoDB""")
            return
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    context_id TEXT,
                    transaction_time REAL NOT NULL,
                    amount_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    probability REAL NOT NULL,
                    threshold REAL NOT NULL,
                    is_fraud INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_prediction_created ON prediction_history(created_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_prediction_model ON prediction_history(model)"
            )
            existing = {row[1] for row in connection.execute("PRAGMA table_info(prediction_history)").fetchall()}
            for column, definition in {
                "route": "TEXT NOT NULL DEFAULT 'approve'",
                "triggered_rules": "TEXT NOT NULL DEFAULT '[]'",
                "top_contributions": "TEXT NOT NULL DEFAULT '[]'",
            }.items():
                if column not in existing:
                    connection.execute(f"ALTER TABLE prediction_history ADD COLUMN {column} {definition}")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS analyst_dispositions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    disposition TEXT NOT NULL CHECK(disposition IN ('APPROVED', 'CONFIRMED_FRAUD', 'ESCALATED')),
                    reviewer_id TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )

    def record(
        self,
        *,
        request_id: str,
        source: str,
        context_id: str | None,
        transaction_time: float,
        amount: float,
        model: str,
        model_version: str,
        feature_version: str,
        probability: float,
        threshold: float,
        is_fraud: bool,
        latency_ms: float,
        route: str = "approve",
        triggered_rules: list[dict[str, object]] | None = None,
        top_contributions: list[dict[str, object]] | None = None,
    ) -> int:
        amount_hash = hashlib.sha256(f"{float(amount):.12g}".encode()).hexdigest()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO prediction_history
                (request_id, source, context_id, transaction_time, amount_hash,
                 model, model_version, feature_version, probability, threshold,
                 is_fraud, route, triggered_rules, top_contributions, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    source,
                    context_id,
                    float(transaction_time),
                    amount_hash,
                    model,
                    model_version,
                    feature_version,
                    float(probability),
                    float(threshold),
                    int(is_fraud),
                    route,
                    json.dumps(triggered_rules or []),
                    json.dumps(top_contributions or []),
                    float(latency_ms),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            return int(cursor.lastrowid)

    def record_disposition(self, request_id: str, disposition: str, reviewer_id: str, notes: str = "") -> None:
        if disposition not in {"APPROVED", "CONFIRMED_FRAUD", "ESCALATED"}:
            raise ValueError("Invalid analyst disposition")
        with self._connect() as connection:
            found = connection.execute("SELECT 1 FROM prediction_history WHERE request_id = ?", (request_id,)).fetchone()
            if found is None:
                raise ValueError(f"Request ID {request_id} was not found")
            connection.execute(
                "INSERT INTO analyst_dispositions (request_id, disposition, reviewer_id, notes, created_at) VALUES (?, ?, ?, ?, ?)",
                (request_id, disposition, reviewer_id, notes, datetime.now(timezone.utc).isoformat()),
            )

    def alerts(self, overdue_seconds: int = 300, limit: int = 100) -> list[dict[str, Any]]:
        """Return flagged predictions with status derived from elapsed wall time."""
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=overdue_seconds)).isoformat()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT p.request_id, p.created_at, p.model, p.probability, p.threshold,
                       p.transaction_time, d.disposition, d.reviewer_id, d.notes,
                       d.created_at AS reviewed_at,
                       CASE WHEN d.id IS NOT NULL THEN 'reviewed'
                            WHEN p.created_at <= ? THEN 'overdue'
                            ELSE 'pending' END AS status
                FROM prediction_history p
                LEFT JOIN analyst_dispositions d ON d.id = (
                    SELECT id FROM analyst_dispositions WHERE request_id = p.request_id
                    ORDER BY id DESC LIMIT 1
                )
                WHERE p.is_fraud = 1
                ORDER BY CASE WHEN d.id IS NULL AND p.created_at <= ? THEN 0
                              WHEN d.id IS NULL THEN 1 ELSE 2 END, p.id DESC
                LIMIT ?
                """,
                (cutoff, cutoff, max(1, min(int(limit), 500))),
            ).fetchall()
        return [dict(row) for row in rows]

    def summary(self, limit: int = 1000) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(SUM(is_fraud), 0) AS alerts,
                       COALESCE(AVG(latency_ms), 0) AS average_latency_ms
                FROM prediction_history
                """
            ).fetchone()
            latencies = [
                float(item["latency_ms"])
                for item in connection.execute(
                    "SELECT latency_ms FROM prediction_history ORDER BY id DESC LIMIT ?",
                    (max(1, min(int(limit), 10_000)),),
                ).fetchall()
            ]
        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0
        total = int(row["total"])
        return {
            "total_predictions": total,
            "fraud_alerts": int(row["alerts"]),
            "alert_rate": (int(row["alerts"]) / total) if total else 0.0,
            "average_latency_ms": float(row["average_latency_ms"]),
            "p95_latency_ms": p95,
        }

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), 500)),),
            ).fetchall()
        return [dict(row) for row in rows]
