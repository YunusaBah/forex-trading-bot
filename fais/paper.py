"""SQLite paper-trade journal; never connects to a broker or submits live orders."""
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import json

class PaperJournal:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                symbol TEXT NOT NULL, action TEXT NOT NULL, confidence REAL NOT NULL,
                rationale TEXT NOT NULL, payload TEXT NOT NULL)""")
    def _connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        db.row_factory=sqlite3.Row
        return db
    def record_signal(self, symbol: str, action: str, confidence: float, rationale: str, payload: dict):
        if action not in {"BUY","SELL","HOLD"}: raise ValueError("Invalid signal action")
        if not 0 <= confidence <= 1: raise ValueError("Confidence must be between 0 and 1")
        with self._connect() as db:
            cur=db.execute("INSERT INTO signals(created_at,symbol,action,confidence,rationale,payload) VALUES(?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(),symbol,action,confidence,rationale,json.dumps(payload)))
            return cur.lastrowid
    def recent(self, limit: int = 50):
        with self._connect() as db:
            rows=db.execute("SELECT * FROM signals ORDER BY id DESC LIMIT ?",(min(max(limit,1),200),)).fetchall()
            return [dict(row) for row in rows]
