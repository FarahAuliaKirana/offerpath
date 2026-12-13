"""SQLite storage: jobs, applications and an append-only status event log."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

from .config import DEFAULT_DB
from .models import STATUS_LABEL, Job

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,          -- fingerprint (cross-source dedupe)
    title         TEXT NOT NULL,
    company       TEXT NOT NULL,
    location      TEXT,
    description   TEXT,
    url           TEXT,
    sources       TEXT,                      -- e.g. "linkedin,glints"
    date_posted   TEXT,
    salary_text   TEXT,
    is_remote     INTEGER DEFAULT 0,
    first_seen    TEXT,
    last_seen     TEXT,
    score         REAL,
    role_label    TEXT,
    breakdown     TEXT,                      -- JSON score explanation
    hidden        INTEGER DEFAULT 0          -- dismissed by the user
);
CREATE TABLE IF NOT EXISTS applications (
    job_id            TEXT PRIMARY KEY REFERENCES jobs(id),
    status            TEXT NOT NULL,
    applied_at        TEXT,
    next_action       TEXT,
    next_action_date  TEXT,
    cv_version        TEXT,
    contact           TEXT,
    notes             TEXT,
    updated_at        TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT REFERENCES jobs(id),
    status      TEXT,
    note        TEXT,
    created_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_score ON jobs(score DESC);
CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    path = Path(path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


# ---------------------------------------------------------------- jobs
def upsert_job(conn: sqlite3.Connection, job: Job, score: dict | None = None) -> bool:
    """Insert or merge a job. Returns True when the job is new."""
    row = conn.execute("SELECT sources, description, url FROM jobs WHERE id = ?", (job.fingerprint,)).fetchone()
    now = _now()
    if row is None:
        conn.execute(
            """INSERT INTO jobs (id, title, company, location, description, url, sources, date_posted,
                                 salary_text, is_remote, first_seen, last_seen, score, role_label, breakdown)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (job.fingerprint, job.title, job.company, job.location, job.description, job.url, job.source,
             job.date_posted, job.salary_text, int(job.is_remote), now, now,
             score and score["total"], score and score["role_label"], score and json.dumps(score)),
        )
        conn.commit()
        return True

    sources = set(filter(None, (row["sources"] or "").split(","))) | {job.source}
    # Keep the longest description and the first URL we saw.
    desc = job.description if len(job.description or "") > len(row["description"] or "") else row["description"]
    url = row["url"] or job.url
    conn.execute(
        "UPDATE jobs SET sources=?, description=?, url=?, last_seen=? WHERE id=?",
        (",".join(sorted(sources)), desc, url, now, job.fingerprint),
    )
    if score:
        set_score(conn, job.fingerprint, score, commit=False)
    conn.commit()
    return False


def set_score(conn: sqlite3.Connection, job_id: str, score: dict, commit: bool = True) -> None:
    conn.execute(
        "UPDATE jobs SET score=?, role_label=?, breakdown=? WHERE id=?",
        (score["total"], score["role_label"], json.dumps(score), job_id),
    )
    if commit:
        conn.commit()


def row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        title=row["title"], company=row["company"], location=row["location"] or "",
        description=row["description"] or "", url=row["url"] or "",
        source=(row["sources"] or "manual").split(",")[0], date_posted=row["date_posted"],
        salary_text=row["salary_text"] or "", is_remote=bool(row["is_remote"]),
    )


def list_jobs(conn: sqlite3.Connection, min_score: float = 0, include_hidden: bool = False) -> list[sqlite3.Row]:
    q = """SELECT j.*, a.status AS app_status FROM jobs j
           LEFT JOIN applications a ON a.job_id = j.id
           WHERE COALESCE(j.score, 0) >= ?"""
    if not include_hidden:
        q += " AND j.hidden = 0"
    return conn.execute(q + " ORDER BY j.score DESC", (min_score,)).fetchall()


def get_job(conn: sqlite3.Connection, job_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()


def hide_job(conn: sqlite3.Connection, job_id: str, hidden: bool = True) -> None:
    conn.execute("UPDATE jobs SET hidden=? WHERE id=?", (int(hidden), job_id))
    conn.commit()


# -------------------------------------------------------- applications
def set_status(conn: sqlite3.Connection, job_id: str, status: str, note: str = "",
               next_action: str | None = None, next_action_date: str | date | None = None) -> None:
    """Move an application to a new stage and append it to the event log."""
    if status not in STATUS_LABEL:
        raise ValueError(f"Unknown status: {status}. Options: {', '.join(STATUS_LABEL)}")
    if get_job(conn, job_id) is None:
        raise KeyError(f"Job {job_id} not found")
    now = _now()
    if isinstance(next_action_date, date):
        next_action_date = next_action_date.isoformat()
    existing = conn.execute("SELECT applied_at FROM applications WHERE job_id=?", (job_id,)).fetchone()
    applied_at = existing["applied_at"] if existing else None
    if applied_at is None and status not in ("disimpan", "mau_daftar"):
        applied_at = now
    conn.execute(
        """INSERT INTO applications (job_id, status, applied_at, next_action, next_action_date, updated_at)
           VALUES (?,?,?,?,?,?)
           ON CONFLICT(job_id) DO UPDATE SET status=excluded.status, applied_at=excluded.applied_at,
               next_action=COALESCE(excluded.next_action, applications.next_action),
               next_action_date=COALESCE(excluded.next_action_date, applications.next_action_date),
               updated_at=excluded.updated_at""",
        (job_id, status, applied_at, next_action, next_action_date, now),
    )
    conn.execute("INSERT INTO events (job_id, status, note, created_at) VALUES (?,?,?,?)",
                 (job_id, status, note, now))
    conn.commit()


def update_application(conn: sqlite3.Connection, job_id: str, **fields) -> None:
    allowed = {"next_action", "next_action_date", "cv_version", "contact", "notes"}
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    conn.execute(f"UPDATE applications SET {sets}, updated_at=? WHERE job_id=?",
                 (*fields.values(), _now(), job_id))
    conn.commit()


def list_applications(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT a.*, j.title, j.company, j.location, j.url, j.score, j.role_label, j.sources
           FROM applications a JOIN jobs j ON j.id = a.job_id
           ORDER BY a.updated_at DESC"""
    ).fetchall()


def events_for(conn: sqlite3.Connection, job_id: str) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM events WHERE job_id=? ORDER BY id", (job_id,)).fetchall()


def all_events(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM events ORDER BY id").fetchall()
