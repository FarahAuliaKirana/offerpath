"""Storage: jobs, applications, an append-only status event log, relevance labels and eval runs.

Two backends behind one interface:
- SQLite (default): a single file in data/, zero setup, used by the laptop install and tests.
- Postgres: set DATABASE_URL=postgresql://... (the Docker deployment does).

The rest of the code writes portable SQL with `?` placeholders and reads rows by column
name or index. `PgConnection` adapts psycopg to that sqlite3-style interface, so no
caller needs to know which database it is talking to.
"""
from __future__ import annotations

import json
import os
import re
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
CREATE TABLE IF NOT EXISTS labels (
    job_id      TEXT REFERENCES jobs(id),
    profile     TEXT NOT NULL,               -- relevance depends on who is searching
    label       INTEGER NOT NULL CHECK (label IN (0, 1, 2)),  -- 0 not relevant, 1 okay, 2 very relevant
    origin      TEXT,                        -- queue | radar | csv | api
    created_at  TEXT,
    split       TEXT DEFAULT 'dev',          -- dev: used to tune rules · test: held out for the verdict
    PRIMARY KEY (job_id, profile)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS cover_letters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT REFERENCES jobs(id),
    method      TEXT,                        -- template | gemini | gemini+repair
    letter      TEXT,
    report      TEXT,                        -- JSON guardrail report
    created_at  TEXT
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    profile     TEXT,
    n_labels    INTEGER,
    results     TEXT,                        -- JSON: metrics per ranker + ablation
    created_at  TEXT
);
CREATE TABLE IF NOT EXISTS embeddings (
    job_id      TEXT,
    model       TEXT,
    vector      TEXT,                        -- JSON list of floats
    PRIMARY KEY (job_id, model)
);
CREATE INDEX IF NOT EXISTS idx_jobs_score ON jobs(score DESC);
CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Row:
    """A result row readable as row["col"], row[0], dict(row) and by iteration (like sqlite3.Row)."""
    __slots__ = ("_keys", "_values", "_index")

    def __init__(self, keys: tuple[str, ...], values: tuple):
        self._keys, self._values = keys, values
        self._index = {k: i for i, k in enumerate(keys)}

    def __getitem__(self, key):
        return self._values[key] if isinstance(key, int) else self._values[self._index[key]]

    def keys(self):
        return list(self._keys)

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __repr__(self):
        return f"Row({dict(zip(self._keys, self._values))!r})"


_QMARK = re.compile(r"\?(?=(?:[^']*'[^']*')*[^']*$)")  # a ? outside single-quoted literals


def _pg_sql(sql: str) -> str:
    """sqlite-style SQL -> psycopg: a literal % must be doubled (psycopg reads every % as a
    placeholder marker, even inside quotes), then each ? outside quotes becomes %s."""
    return _QMARK.sub("%s", sql.replace("%", "%%"))


class PgConnection:
    """Just enough of sqlite3.Connection on top of psycopg: execute/commit/executescript."""
    backend = "postgres"

    def __init__(self, url: str):
        import psycopg

        def row_factory(cursor):
            keys = tuple(c.name for c in cursor.description or ())
            return lambda values: Row(keys, values)
        # Autocommit: the app is single-user and every write is a short statement; it also
        # keeps a long-lived dashboard connection from sitting "idle in transaction".
        self._conn = psycopg.connect(url, autocommit=True, row_factory=row_factory)

    def execute(self, sql: str, params=()):
        return self._conn.execute(_pg_sql(sql), tuple(params))

    def executescript(self, script: str) -> None:
        self._conn.execute(script)

    def commit(self) -> None:  # autocommit
        pass

    def close(self) -> None:
        self._conn.close()


def _pg_schema(schema: str) -> str:
    return (schema.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
                  .replace(" REAL", " DOUBLE PRECISION"))


def backend(conn) -> str:
    return getattr(conn, "backend", "sqlite")


def database_url() -> str | None:
    url = os.getenv("DATABASE_URL", "")
    return url if url.startswith(("postgres://", "postgresql://")) else None


def connect(path: str | Path | None = None):
    """Open the configured database: DATABASE_URL (Postgres) if set, else the SQLite file.
    An explicit `path` wins; it may itself be a postgresql:// URL."""
    target = str(path) if path is not None else (database_url() or str(DEFAULT_DB))
    if target.startswith(("postgres://", "postgresql://")):
        conn = PgConnection(target)
        conn.executescript(_pg_schema(SCHEMA))
        conn.execute("ALTER TABLE labels ADD COLUMN IF NOT EXISTS split TEXT DEFAULT 'dev'")
        return conn
    path = Path(target)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    # timeout: the daily task and the dashboard may write at the same time; wait instead of failing
    conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    if "split" not in {r["name"] for r in conn.execute("PRAGMA table_info(labels)")}:  # pre-split databases
        conn.execute("ALTER TABLE labels ADD COLUMN split TEXT DEFAULT 'dev'")
        conn.commit()
    return conn


# ----------------------------------------------------------- migration
TABLES = ["jobs", "applications", "events", "labels", "meta", "cover_letters", "eval_runs", "embeddings"]  # FK order
SERIAL_TABLES = ["events", "cover_letters", "eval_runs"]


def copy_database(src, dst) -> dict[str, int]:
    """Copy every row from one database to another (e.g. the SQLite file into Postgres).
    Idempotent: rows that already exist are skipped, so a re-run only adds what is new."""
    counts = {}
    for table in TABLES:
        rows = src.execute(f"SELECT * FROM {table}").fetchall()
        if not rows:
            counts[table] = 0
            continue
        cols = rows[0].keys()
        sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
               f"ON CONFLICT DO NOTHING")
        for r in rows:
            dst.execute(sql, tuple(r[c] for c in cols))
        counts[table] = len(rows)
    if backend(dst) == "postgres":  # explicit ids were inserted: move each sequence past them
        for table in SERIAL_TABLES:
            dst.execute(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                        f"COALESCE((SELECT MAX(id) FROM {table}), 0) + 1, false)")
    dst.commit()
    return counts


# ---------------------------------------------------------------- meta
def get_meta(conn, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def put_meta(conn, key: str, value: str) -> None:
    conn.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                 (key, value))
    conn.commit()


# ---------------------------------------------------------------- jobs
def upsert_job(conn: sqlite3.Connection, job: Job, score: dict | None = None) -> bool:
    """Insert or merge a job. Returns True when the job is new.

    A record that is the same opening under a slightly different title or city spelling
    (see dedupe.py) is merged into the existing one instead of becoming a new job."""
    from .dedupe import find_duplicate

    job_id = job.fingerprint
    row = conn.execute("SELECT sources, description, url FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None and (dup := find_duplicate(conn, job)):
        job_id = dup
        row = conn.execute("SELECT sources, description, url FROM jobs WHERE id = ?", (job_id,)).fetchone()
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
        (",".join(sorted(sources)), desc, url, now, job_id),
    )
    if score and job_id == job.fingerprint:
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
    return conn.execute(q + " ORDER BY j.score DESC NULLS LAST", (min_score,)).fetchall()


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


# -------------------------------------------------------------- labels
LABELS = {2: "Cocok banget", 1: "Lumayan", 0: "Tidak cocok"}


def set_label(conn: sqlite3.Connection, job_id: str, profile: str, label: int | None, origin: str = "radar") -> None:
    """Store a graded relevance label (None removes it)."""
    if label is None:
        conn.execute("DELETE FROM labels WHERE job_id = ? AND profile = ?", (job_id, profile))
    else:
        if label not in LABELS:
            raise ValueError(f"label must be 0, 1 or 2, got {label!r}")
        if not get_job(conn, job_id):
            raise KeyError(job_id)
        # A relabel keeps the job in the split it was first labeled in.
        conn.execute("""INSERT INTO labels (job_id, profile, label, origin, created_at, split) VALUES (?,?,?,?,?,?)
                        ON CONFLICT(job_id, profile) DO UPDATE SET label = excluded.label,
                        origin = excluded.origin, created_at = excluded.created_at""",
                     (job_id, profile, int(label), origin, _now(), label_split(conn, profile)))
    conn.commit()


def labels_for(conn: sqlite3.Connection, profile: str) -> dict[str, int]:
    return {r["job_id"]: r["label"] for r in
            conn.execute("SELECT job_id, label FROM labels WHERE profile = ?", (profile,))}


def labeled_jobs(conn: sqlite3.Connection, profile: str, split: str | None = None) -> list[sqlite3.Row]:
    q = "SELECT j.*, l.label, l.split FROM labels l JOIN jobs j ON j.id = l.job_id WHERE l.profile = ?"
    args: tuple = (profile,)
    if split:
        q, args = q + " AND l.split = ?", (profile, split)
    return conn.execute(q + " ORDER BY j.id", args).fetchall()


def label_split(conn: sqlite3.Connection, profile: str) -> str:
    """Split that new labels go into: 'dev' until the dev set is frozen, then 'test'."""
    return get_meta(conn, f"label_split:{profile}") or "dev"


def freeze_dev_set(conn: sqlite3.Connection, profile: str) -> int:
    """Close the dev set: every label added from now on is held out as test data."""
    put_meta(conn, f"label_split:{profile}", "test")
    return conn.execute("SELECT COUNT(*) FROM labels WHERE profile = ? AND split = 'dev'", (profile,)).fetchone()[0]


def split_counts(conn: sqlite3.Connection, profile: str) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {"dev": {0: 0, 1: 0, 2: 0}, "test": {0: 0, 1: 0, 2: 0}}
    for r in conn.execute("SELECT split, label, COUNT(*) n FROM labels WHERE profile = ? GROUP BY split, label",
                          (profile,)):
        out.setdefault(r["split"] or "dev", {0: 0, 1: 0, 2: 0})[r["label"]] = r["n"]
    return out


def save_eval_run(conn: sqlite3.Connection, profile: str, n_labels: int, results: dict) -> None:
    conn.execute("INSERT INTO eval_runs (profile, n_labels, results, created_at) VALUES (?,?,?,?)",
                 (profile, n_labels, json.dumps(results), _now()))
    conn.commit()


def eval_runs(conn: sqlite3.Connection, profile: str) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM eval_runs WHERE profile = ? ORDER BY id", (profile,)).fetchall()
