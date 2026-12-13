"""Import the existing SQLite history into MySQL without modifying the source.

Run inside the API container: python -m scripts.migrate_prediction_history
Stop replay traffic while importing. Re-running skips rows already imported from
the same source file. Back up both databases before moving production data.
"""
import hashlib
import sqlite3
from pathlib import Path

from app.services.prediction_history import DEFAULT_PATH, PredictionHistoryRepository


def main() -> None:
    source = Path(DEFAULT_PATH)
    if not source.is_file():
        raise SystemExit(f"SQLite history does not exist: {source}")
    repository = PredictionHistoryRepository()
    if not repository.mysql:
        raise SystemExit("Set PREDICTION_HISTORY_BACKEND=mysql before migrating")
    source_key = hashlib.sha256(str(source.resolve()).encode()).hexdigest()
    with sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True) as sqlite, repository._connect() as mysql:
        sqlite.row_factory = sqlite3.Row
        mysql.execute("""CREATE TABLE IF NOT EXISTS prediction_history_imports (
            source_key CHAR(64) NOT NULL, table_name VARCHAR(32) NOT NULL,
            source_id BIGINT NOT NULL, PRIMARY KEY (source_key, table_name, source_id)
        ) ENGINE=InnoDB""")
        for table in ("prediction_history", "analyst_dispositions"):
            if not sqlite.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            rows = sqlite.execute(f"SELECT * FROM {table} ORDER BY id")
            count = 0
            for row in rows:
                if mysql.execute("SELECT 1 FROM prediction_history_imports WHERE source_key=? AND table_name=? AND source_id=?", (source_key, table, row['id'])).fetchone():
                    continue
                data = dict(row)
                data.pop('id')
                if table == 'prediction_history':
                    for column, default in {'route': 'approve', 'triggered_rules': '[]', 'top_contributions': '[]'}.items():
                        data.setdefault(column, default)
                columns = ', '.join(data)
                placeholders = ', '.join('?' for _ in data)
                mysql.execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(data.values()))
                mysql.execute("INSERT INTO prediction_history_imports (source_key, table_name, source_id) VALUES (?, ?, ?)", (source_key, table, row['id']))
                count += 1
            print(f"{table}: imported {count} rows")


if __name__ == '__main__':
    main()
