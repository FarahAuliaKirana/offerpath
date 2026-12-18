"""Service layer: ingest → dedupe → score → store, plus tracker rules.

Both the REST API (api.py) and the Streamlit UI (app.py) call these functions,
so business logic lives in exactly one place.
"""
from __future__ import annotations

import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, timedelta

from . import db
from .config import load_preferences
from .dedupe import find_duplicate
from .models import ACTIVE_STATUSES, CLOSED_STATUSES, Job
from .scoring import score_job
from .sources import careers, indonesia, jobboards, social
from .sources.base import log

STALE_DAYS = 14  # no news for this long → suggest a follow-up

Progress = Callable[[str], None] | None

# Platforms that search all of Indonesia: called once per term, location ignored.
NATIONAL_SOURCES = {"kalibrr": indonesia.kalibrr, "glints": indonesia.glints, "dealls": indonesia.dealls}


def _plan(prefs: dict, enabled: dict) -> Iterator[tuple[str, str, Callable[[], Iterable[Job]]]]:
    """Yield (source, label, thunk) for every request a full fetch makes."""
    s = prefs["search"]
    n = s["results_per_query"]
    if enabled.get("jobspy"):
        for term in s["terms"]:
            for loc in s["locations"]:
                yield ("jobspy", f"{term} @ {loc}",
                       lambda t=term, l=loc: jobboards.fetch(t, l, n, s["sites"], s.get("hours_old")))
    for name, fn in NATIONAL_SOURCES.items():
        if enabled.get(name):
            for term in s["terms"]:
                yield (name, term, lambda f=fn, t=term: f(t, "Indonesia", n))
    if enabled.get("careers") and prefs.get("careers"):
        c = prefs["careers"]
        for provider, companies in c["boards"].items():  # one step per board: a timeout costs one company
            for board, spec in (companies or {}).items():
                name = spec if isinstance(spec, str) else spec["name"]
                yield ("careers", f"{name} ({provider})",
                       lambda one={provider: {board: spec}}: careers.fetch_boards(one, c["keep_title"]))


def run_fetch(conn: sqlite3.Connection, prefs: dict | None = None, on_progress: Progress = None,
              sources: dict | None = None, **search_overrides) -> dict:
    """Run every enabled source. A failing source is logged and skipped."""
    prefs = prefs or load_preferences()
    if search_overrides:
        prefs = {**prefs, "search": {**prefs["search"], **search_overrides}}
    enabled = sources or prefs.get("sources", {"jobspy": True})
    say = on_progress or (lambda _m: None)
    stats: Counter = Counter()
    errors: list[str] = []
    steps = list(_plan(prefs, enabled))
    for i, (source, label, thunk) in enumerate(steps, 1):
        say(f"[{i}/{len(steps)}] {source}: {label}")
        try:
            for job in thunk():
                stats["fetched"] += 1
                stats[f"src:{job.source}"] += 1
                if db.upsert_job(conn, job, score_job(job, prefs)):
                    stats["new"] += 1
        except Exception as e:  # one broken source must not stop the run
            msg = f"{source} ({label}): {type(e).__name__}: {str(e)[:120]}"
            errors.append(msg)
            log.warning(msg)
            say(f"   ⚠ {msg}")
        if source == "jobspy":
            time.sleep(2)  # be polite to LinkedIn
    return {**stats, "errors": errors}


def add_post(conn: sqlite3.Connection, text: str, source: str = "instagram", url: str = "",
             use_llm: bool | None = None) -> tuple[str, dict, str]:
    job, _, method = social.parse_post(text, source=source, url=url, use_llm=use_llm)
    score = score_job(job)
    db.upsert_job(conn, job, score)
    # A near-identical opening may already exist; then the post was merged into that record.
    job_id = job.fingerprint if db.get_job(conn, job.fingerprint) else find_duplicate(conn, job)
    return job_id, score, method


def rescore_all(conn: sqlite3.Connection) -> int:
    """Re-score every stored job (after editing the config or switching profile)."""
    load_preferences.cache_clear()
    prefs = load_preferences()
    rows = conn.execute("SELECT * FROM jobs").fetchall()
    for r in rows:
        db.set_score(conn, r["id"], score_job(db.row_to_job(r), prefs), commit=False)
    conn.commit()
    return len(rows)


def needs_rescore(conn: sqlite3.Connection) -> bool:
    """True when stored scores were computed under a different profile."""
    pid = load_preferences()["profile"]["id"]
    field = ("breakdown::json->>'profile'" if db.backend(conn) == "postgres"
             else "json_extract(breakdown, '$.profile')")
    row = conn.execute(f"SELECT 1 FROM jobs WHERE breakdown IS NOT NULL AND "
                       f"COALESCE({field}, '') != ? LIMIT 1", (pid,)).fetchone()
    return row is not None


def reminders(conn: sqlite3.Connection, today: date | None = None) -> list[dict]:
    """Everything that needs a follow-up today (UI text is Indonesian)."""
    today = today or date.today()
    out = []
    for a in db.list_applications(conn):
        due = a["next_action_date"]
        if due and due <= today.isoformat() and a["status"] not in CLOSED_STATUSES:
            out.append({"job_id": a["job_id"], "kind": "due", "company": a["company"], "title": a["title"],
                        "text": f"{a['next_action'] or 'Tindak lanjut'} — jatuh tempo {due}"})
        elif a["status"] in ACTIVE_STATUSES and a["updated_at"]:
            idle = (today - datetime.fromisoformat(a["updated_at"]).date()).days
            if idle >= STALE_DAYS:
                out.append({"job_id": a["job_id"], "kind": "stale", "company": a["company"], "title": a["title"],
                            "text": f"{idle} hari tanpa kabar — kirim follow-up atau tandai ghosting"})
    return out


# Automatic next step when a status changes: (text shown in UI, days until due).
NEXT_STEP = {
    "mau_daftar": ("Kirim lamaran (sesuaikan CV)", 3),
    "sudah_daftar": ("Follow-up ke recruiter jika belum ada kabar", 10),
    "tes_online": ("Kerjakan tes / take-home", 3),
    "interview_hr": ("Kirim thank-you note + tanya timeline", 1),
    "interview_user": ("Kirim thank-you note + tanya timeline", 1),
    "offer": ("Balas offer (negosiasi/terima)", 3),
}


def default_next_action(status: str, today: date | None = None) -> tuple[str | None, str | None]:
    if status not in NEXT_STEP:
        return None, None
    text, days = NEXT_STEP[status]
    return text, ((today or date.today()) + timedelta(days=days)).isoformat()


def change_status(conn: sqlite3.Connection, job_id: str, status: str, note: str = "") -> None:
    nxt, due = default_next_action(status)
    db.set_status(conn, job_id, status, note, nxt, due)
