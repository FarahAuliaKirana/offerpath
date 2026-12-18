"""REST API — `uv run uvicorn offerpath.api:app --reload`, docs at /docs.

A thin HTTP layer over the same service functions the Streamlit UI uses.
Lets other clients (a Telegram bot, a browser extension, a cron job on a
server) ingest posts and update applications without touching the database.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from . import config, cv_profile, db, evaluate, pipeline
from .config import DEFAULT_DB
from .models import STATUS_LABEL

app = FastAPI(
    title="Offerpath API",
    version="0.3.0",
    description="Find, rank and track AI/ML internship applications.",
)

StatusCode = Literal[tuple(STATUS_LABEL)]  # type: ignore[valid-type]


def get_conn() -> Iterator[sqlite3.Connection]:
    conn = db.connect(app.state.db_path if hasattr(app.state, "db_path") else DEFAULT_DB)
    try:
        yield conn
    finally:
        conn.close()


# ------------------------------------------------------------------ schemas
class ScorePart(BaseModel):
    score: float
    reason: str


class JobOut(BaseModel):
    id: str
    title: str
    company: str
    location: str | None
    url: str | None
    sources: str | None
    score: float | None
    role_label: str | None
    tier: str = "unknown"
    paid: str = "unknown"
    flags: list[str] = []
    status: str | None = None


class JobDetail(JobOut):
    description: str | None
    parts: dict[str, ScorePart] = {}


class PostIn(BaseModel):
    text: str = Field(min_length=20, description="Caption / text of a job post")
    source: str = "instagram"
    url: str = ""


class PostOut(BaseModel):
    job_id: str
    score: float
    extraction: str


class StatusIn(BaseModel):
    status: StatusCode
    note: str = ""


class FetchIn(BaseModel):
    sources: list[Literal["jobspy", "kalibrr", "glints", "dealls", "careers"]] | None = None


def _job_out(row: sqlite3.Row, detail: bool = False) -> dict:
    b = json.loads(row["breakdown"]) if row["breakdown"] else {}
    keys = row.keys()
    out = {k: row[k] for k in ("id", "title", "company", "location", "url", "sources", "score", "role_label")}
    out |= {"tier": b.get("tier", "unknown"), "paid": b.get("paid", "unknown"), "flags": b.get("flags", []),
            "status": row["app_status"] if "app_status" in keys else None}
    if detail:
        out |= {"description": row["description"], "parts": b.get("parts", {})}
    return out


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/jobs", response_model=list[JobOut])
def list_jobs(min_score: float = 0, tier: str | None = None, limit: int = Query(50, le=500),
              conn: sqlite3.Connection = Depends(get_conn)):
    jobs = [_job_out(r) for r in db.list_jobs(conn, min_score)]
    if tier:
        jobs = [j for j in jobs if j["tier"] == tier]
    return jobs[:limit]


@app.get("/jobs/{job_id}", response_model=JobDetail)
def get_job(job_id: str, conn: sqlite3.Connection = Depends(get_conn)):
    row = conn.execute("""SELECT j.*, a.status AS app_status FROM jobs j
                          LEFT JOIN applications a ON a.job_id = j.id WHERE j.id = ?""", (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "job not found")
    return _job_out(row, detail=True)


@app.post("/posts", response_model=PostOut, status_code=201)
def ingest_post(body: PostIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Turn a social-media job post into a scored job (LLM extraction if configured)."""
    job_id, score, method = pipeline.add_post(conn, body.text, body.source, body.url)
    return {"job_id": job_id, "score": score["total"], "extraction": method}


@app.post("/jobs/{job_id}/status", status_code=204)
def set_status(job_id: str, body: StatusIn, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        pipeline.change_status(conn, job_id, body.status, body.note)
    except KeyError:
        raise HTTPException(404, "job not found")


@app.get("/applications")
def applications(conn: sqlite3.Connection = Depends(get_conn)):
    return [dict(a) for a in db.list_applications(conn)]


@app.get("/applications/{job_id}/events")
def events(job_id: str, conn: sqlite3.Connection = Depends(get_conn)):
    return [dict(e) for e in db.events_for(conn, job_id)]


@app.get("/reminders")
def reminders(conn: sqlite3.Connection = Depends(get_conn)):
    return pipeline.reminders(conn)


def _fetch_job(sources: list[str] | None, db_path) -> None:
    conn = db.connect(db_path)
    try:
        pipeline.run_fetch(conn, sources={s: True for s in sources} if sources else None)
    finally:
        conn.close()


@app.post("/fetch", status_code=202)
def fetch(body: FetchIn, tasks: BackgroundTasks):
    """Start a scrape in the background (it takes minutes); poll /jobs afterwards."""
    tasks.add_task(_fetch_job, body.sources, getattr(app.state, "db_path", DEFAULT_DB))
    return {"accepted": True, "sources": body.sources or "all enabled"}


# ----------------------------------------------------------------- profiles
class ProfileRef(BaseModel):
    id: str


@app.get("/profiles")
def profiles():
    """Preset and CV-generated profiles, plus which one is active."""
    return {"active": config.active_profile(), "profiles": config.list_profiles()}


@app.put("/profiles/active")
def set_profile(body: ProfileRef, conn: sqlite3.Connection = Depends(get_conn)):
    """Switch profile and re-score every stored job under it."""
    try:
        config.set_active_profile(body.id)
    except KeyError:
        raise HTTPException(404, "profile not found")
    return {"active": body.id, "rescored": pipeline.rescore_all(conn)}


@app.post("/profiles/from-cv")
async def profile_from_cv(cv: UploadFile = File(...), goal: str = Form(""), save: bool = Form(False)):
    """Build a search profile from a CV (PDF/DOCX/TXT). The CV itself is never stored."""
    try:
        text = cv_profile.read_cv(await cv.read(), cv.filename or "cv.txt")
    except ValueError as err:
        raise HTTPException(422, str(err))
    profile, method = cv_profile.generate_profile(text, goal)
    saved = config.save_user_profile(profile["profile"]["label"], profile).stem if save else None
    return {"method": method, "saved_as": saved, "profile": profile}


# ------------------------------------------------------------- evaluation
class LabelIn(BaseModel):
    label: int | None = Field(description="0 not relevant, 1 okay, 2 very relevant; null removes the label")


@app.put("/jobs/{job_id}/label", status_code=204)
def label_job(job_id: str, body: LabelIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Relevance label for the active profile, used by /eval."""
    try:
        db.set_label(conn, job_id, config.active_profile(), body.label, "api")
    except KeyError:
        raise HTTPException(404, "job not found")
    except ValueError as err:
        raise HTTPException(422, str(err))


@app.get("/eval/queue")
def eval_queue(limit: int = Query(10, le=100), conn: sqlite3.Connection = Depends(get_conn)):
    """Next jobs to label, stratified across score quantiles. Scores are omitted on purpose."""
    return [{"id": r["id"], "title": r["title"], "company": r["company"], "location": r["location"],
             "url": r["url"]} for r in evaluate.label_queue(conn, config.active_profile(), limit)]


@app.post("/ltr/train")
def ltr_train(monotone: bool = True, conn: sqlite3.Connection = Depends(get_conn)):
    """Learn component weights from the active profile's dev labels (pairwise logistic)."""
    from offerpath import ltr
    try:
        m = ltr.train(conn, monotone=monotone)
    except ValueError as err:
        raise HTTPException(422, str(err))
    return {**{k: m[k] for k in ("profile", "n_train", "l2", "cv_ndcg", "monotone")}, "weights": ltr.weight_table(m)}


@app.post("/eval")
def run_eval(k: int = 10, embeddings: bool = False, split: str = Query("all", pattern="^(dev|test|all)$"),
             conn: sqlite3.Connection = Depends(get_conn)):
    """Rank the labeled jobs with every ranker and report NDCG@k, precision@k, AUC and ablation."""
    return evaluate.evaluate(conn, k=k, embeddings=embeddings, split=None if split == "all" else split)
