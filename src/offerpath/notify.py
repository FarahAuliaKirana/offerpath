"""Daily digest to Telegram: new top-graded openings and follow-ups that are due.

Setup: create a bot with @BotFather, put TELEGRAM_BOT_TOKEN in .env, send the bot any
message, then run `offerpath notify chat-id` and put the number in TELEGRAM_CHAT_ID.

A watermark in the `meta` table remembers the last job that was announced, and it only
moves after Telegram accepts the message, so a failed send is retried the next day
instead of silently dropping openings.
"""
from __future__ import annotations

import html
import json
import os
import sqlite3
import urllib.parse
import urllib.request

from . import pipeline
from .scoring import grade

WATERMARK = "notify:last_first_seen"
UNREACHABLE = {"abroad", "foreign_remote", "outside_area"}
MAX_JOBS = 10


def new_openings(conn: sqlite3.Connection, min_score: float = 75) -> list[sqlite3.Row]:
    """Openings first seen after the watermark, above the threshold, and reachable."""
    mark = conn.execute("SELECT value FROM meta WHERE key = ?", (WATERMARK,)).fetchone()
    rows = conn.execute(
        """SELECT j.* FROM jobs j LEFT JOIN applications a ON a.job_id = j.id
           WHERE j.hidden = 0 AND a.job_id IS NULL AND j.score >= ? AND j.first_seen > ?
           ORDER BY j.score DESC""", (min_score, mark["value"] if mark else "")).fetchall()
    return [r for r in rows if not UNREACHABLE & set(json.loads(r["breakdown"] or "{}").get("flags", []))]


def digest(openings: list[sqlite3.Row], reminders: list[dict]) -> str | None:
    """Telegram HTML message, or None when there is nothing worth a notification."""
    if not openings and not reminders:
        return None
    e = html.escape
    lines = ["<b>Offerpath · ringkasan hari ini</b>"]
    if openings:
        lines.append(f"\n<b>{len(openings)} lowongan baru grade A</b>")
        for r in openings[:MAX_JOBS]:
            letter, _ = grade(r["score"])
            sal = f" · {e(r['salary_text'])}" if r["salary_text"] else ""
            title = f'<a href="{e(r["url"], quote=True)}">{e(r["title"])}</a>' if r["url"] else e(r["title"])
            lines.append(f"• <b>{r['score']:.0f} {letter}</b> {title}\n   {e(r['company'])} · "
                         f"{e(r['location'] or 'lokasi tidak disebut')}{sal}")
        if len(openings) > MAX_JOBS:
            lines.append(f"…dan {len(openings) - MAX_JOBS} lainnya di Radar.")
    if reminders:
        lines.append(f"\n<b>{len(reminders)} perlu ditindaklanjuti</b>")
        lines += [f"• {e(r['company'])} — {e(r['title'])}: {e(r['text'])}" for r in reminders[:MAX_JOBS]]
    return "\n".join(lines)


def _api(method: str, token: str, params: dict | None = None) -> dict:
    data = urllib.parse.urlencode(params).encode() if params else None
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/{method}", data=data)
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read())
    if not body.get("ok"):
        raise RuntimeError(f"Telegram {method} failed: {body.get('description')}")
    return body


def send(text: str, token: str | None = None, chat_id: str | None = None) -> None:
    token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env (see `offerpath notify --help`).")
    _api("sendMessage", token, {"chat_id": chat_id, "text": text, "parse_mode": "HTML",
                                "disable_web_page_preview": "true"})


def chat_ids(token: str | None = None) -> list[tuple[str, str]]:
    """Chats that recently messaged the bot: (chat id, name), to fill in TELEGRAM_CHAT_ID."""
    token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN in .env first.")
    seen = {}
    for u in _api("getUpdates", token).get("result", []):
        chat = (u.get("message") or u.get("edited_message") or {}).get("chat") or {}
        if chat:
            seen[str(chat["id"])] = chat.get("username") or chat.get("first_name") or chat.get("title") or ""
    return list(seen.items())


def run(conn: sqlite3.Connection, min_score: float = 75, dry_run: bool = False) -> dict:
    """Build the digest, send it, then advance the watermark."""
    openings = new_openings(conn, min_score)
    due = pipeline.reminders(conn)
    text = digest(openings, due)
    if text and not dry_run:
        send(text)
    newest = conn.execute("SELECT MAX(first_seen) m FROM jobs").fetchone()["m"]
    if not dry_run and newest:  # only after a successful send (send raises otherwise)
        conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (WATERMARK, newest))
        conn.commit()
    return {"openings": len(openings), "reminders": len(due), "sent": bool(text) and not dry_run, "text": text}
