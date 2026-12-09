"""SQLite storage for reports. Swap for PostgreSQL/PostGIS in production."""
import json
import sqlite3
from datetime import datetime

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT,
    lat REAL, lon REAL,
    text TEXT,
    image_path TEXT,
    phash TEXT,
    severity TEXT,
    confidence REAL,
    norm_entropy REAL,
    urgency TEXT,
    status TEXT,            -- verified | needs_review | rejected
    reasons TEXT,           -- JSON list
    details TEXT,           -- JSON blob
    reviewed_by TEXT,
    is_demo INTEGER DEFAULT 0
);
"""


def connect(path=config.DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def insert_report(con, r: dict) -> int:
    cur = con.execute(
        """INSERT INTO reports (created_at, source, lat, lon, text, image_path, phash, severity,
           confidence, norm_entropy, urgency, status, reasons, details, is_demo)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (r.get("created_at") or datetime.now().isoformat(timespec="seconds"), r.get("source"),
         r.get("lat"), r.get("lon"), r.get("text"), r.get("image_path"), r.get("phash"),
         r.get("severity"), r.get("confidence"), r.get("norm_entropy"), r.get("urgency"),
         r.get("status"), json.dumps(r.get("reasons", [])),
         json.dumps(r.get("details", {}), default=str), int(r.get("is_demo", 0))))
    con.commit()
    return cur.lastrowid


def all_hashes(con):
    return [(row["id"], row["phash"]) for row in con.execute("SELECT id, phash FROM reports")]


def fetch(con, status=None, since_hours=None):
    q, args = "SELECT * FROM reports WHERE 1=1", []
    if status:
        q += " AND status = ?"
        args.append(status)
    if since_hours:
        q += " AND created_at >= datetime('now', 'localtime', ?)"
        args.append(f"-{int(since_hours)} hours")
    rows = [dict(r) for r in con.execute(q + " ORDER BY created_at DESC", args)]
    for r in rows:
        r["reasons"] = json.loads(r["reasons"] or "[]")
    return rows


def set_status(con, report_id, status, reviewer="officer"):
    con.execute("UPDATE reports SET status=?, reviewed_by=? WHERE id=?", (status, reviewer, report_id))
    con.commit()
