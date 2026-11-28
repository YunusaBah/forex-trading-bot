"""Durable signal journal: PostgreSQL when DATABASE_URL is set, SQLite otherwise."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

class PaperJournal:
    def __init__(self, path: str, database_url: str | None = None):
        self.path = path
        self.database_url = database_url or os.getenv("DATABASE_URL")
        if self.database_url:
            try:
                import psycopg
                from psycopg.rows import dict_row
            except ImportError as exc:
                raise RuntimeError("DATABASE_URL is set but psycopg is not installed") from exc
            self._psycopg, self._dict_row = psycopg, dict_row
            with self._connect() as db:
                db.execute("""CREATE TABLE IF NOT EXISTS fais_signals (
                    id BIGSERIAL PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL,
                    symbol TEXT NOT NULL, action TEXT NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL, rationale TEXT NOT NULL,
                    payload JSONB NOT NULL)""")
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.execute("""CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL, action TEXT NOT NULL, confidence REAL NOT NULL,
                    rationale TEXT NOT NULL, payload TEXT NOT NULL)""")

    def _connect(self):
        if self.database_url:
            return self._psycopg.connect(self.database_url, connect_timeout=10,
                                         sslmode="require", row_factory=self._dict_row)
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def record_signal(self, symbol: str, action: str, confidence: float,
                      rationale: str, payload: dict):
        if action not in {"BUY", "SELL", "HOLD"}:
            raise ValueError("Invalid signal action")
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        created = datetime.now(timezone.utc)
        with self._connect() as db:
            if self.database_url:
                cur = db.execute("""INSERT INTO fais_signals
                    (created_at,symbol,action,confidence,rationale,payload)
                    VALUES(%s,%s,%s,%s,%s,%s) RETURNING id""",
                    (created, symbol, action, confidence, rationale,
                     self._psycopg.types.json.Jsonb(payload)))
                return cur.fetchone()["id"]
            cur = db.execute("""INSERT INTO signals
                (created_at,symbol,action,confidence,rationale,payload)
                VALUES(?,?,?,?,?,?)""",
                (created.isoformat(), symbol, action, confidence, rationale,
                 json.dumps(payload)))
            return cur.lastrowid

    def recent(self, limit: int = 50):
        limit = min(max(int(limit), 1), 200)
        with self._connect() as db:
            if self.database_url:
                rows = db.execute("""SELECT id,created_at,symbol,action,confidence,
                    rationale,payload FROM fais_signals ORDER BY id DESC LIMIT %s""",
                    (limit,)).fetchall()
                return [dict(row) for row in rows]
            rows = db.execute("SELECT * FROM signals ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(row) for row in rows]
