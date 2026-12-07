"""SQLite persistence for local prediction history."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class PredictionStore:
    """Small SQLite repository for inference audit history."""

    def __init__(self, path: str = "data/predictions.db"):
        """Create the database file and prediction table when required."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    probability REAL NOT NULL,
                    predicted_class INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )

    def _connect(self):
        """Open a row-enabled SQLite connection."""
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def add(self, result: dict, payload: dict, latency_ms: float) -> None:
        """Persist a prediction and its input payload."""
        with self._connect() as connection:
            connection.execute(
                (
                    "INSERT INTO predictions("
                    "created_at, probability, predicted_class, latency_ms, payload"
                    ") VALUES (?, ?, ?, ?, ?)"
                ),
                (
                    datetime.now(UTC).isoformat(),
                    result["fraud_probability"],
                    result["predicted_class"],
                    latency_ms,
                    json.dumps(payload),
                ),
            )

    def recent(self, limit: int = 50) -> list[dict]:
        """Return newest predictions with safe bounded pagination."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
                (min(max(limit, 1), 500),),
            ).fetchall()

        return [dict(row) for row in rows]

    def summary(self) -> dict:
        """Aggregate operational prediction statistics from actual persisted rows."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) n, SUM(predicted_class) fraud, "
                "AVG(latency_ms) latency FROM predictions"
            ).fetchone()

        total = row["n"] or 0
        fraud_count = row["fraud"] or 0

        return {
            "total_transactions": total,
            "fraud_alerts": fraud_count,
            "legitimate_transactions": total - fraud_count,
            "average_latency_ms": row["latency"] or 0,
            "fraud_percentage": (fraud_count * 100 / total if total else 0),
        }
