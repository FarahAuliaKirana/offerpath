import zlib

import numpy as np
import pytest

from offerpath import db, evaluate, matching
from offerpath.models import Job
from offerpath.scoring import score_job

CV = """SUMMARY
Student who builds machine learning and backend services.

PROJECTS
Plant Disease Detector\tPython, PyTorch, YOLOv8\t2025
Trained an object detection model for leaf disease photos with computer vision.
Exported the detector to run on a phone for offline vision inference in the field.
Payments API\tGo, Redis, PostgreSQL\t2026
Built a payments backend in Go with Redis caching and PostgreSQL storage.
"""


def fake_embed(texts, model=matching.MODEL):
    """Bag of hashed words: similar wording → similar vectors, no model download."""
    out = np.zeros((len(texts), 64))
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, zlib.crc32(w.strip(".,:").encode()) % 64] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-9)


CALLS: list[int] = []


@pytest.fixture
def conn(monkeypatch):
    calls = CALLS
    calls.clear()

    def counting(texts, model=matching.MODEL):
        calls.append(len(texts))
        return fake_embed(texts, model)
    monkeypatch.setattr(matching, "embed", counting)
    matching._cv_vectors.cache_clear()
    c = db.connect(":memory:")
    for title, desc in [("Computer Vision Intern", "object detection model for photos, computer vision inference"),
                        ("Backend Engineer Intern", "build a backend in Go with Redis and PostgreSQL"),
                        ("Marketing Intern", "social media campaigns and brand partnerships")]:
        job = Job(title=title, company="Tokopedia", location="Jakarta", description=desc)
        db.upsert_job(c, job, score_job(job))
    return c


def _rows(conn):
    return conn.execute("SELECT * FROM jobs ORDER BY title").fetchall()


def test_match_points_each_job_at_the_right_project(conn):
    rows = _rows(conn)
    best = {r["title"]: m["evidence"]["source"] for r, m in zip(rows, matching.match(conn, rows, CV))}
    assert best["Computer Vision Intern"] == "Plant Disease Detector"
    assert best["Backend Engineer Intern"] == "Payments API"
    scores = {r["title"]: m["score"] for r, m in zip(rows, matching.match(conn, rows, CV))}
    assert scores["Marketing Intern"] < min(scores["Computer Vision Intern"], scores["Backend Engineer Intern"])


def test_job_vectors_are_cached(conn):
    rows = _rows(conn)
    matching.job_vectors(conn, rows)
    n = len(CALLS)
    matching.job_vectors(conn, rows)
    assert len(CALLS) == n          # nothing re-embedded
    assert conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 3


def test_top_evidence_lists_one_item_per_project(conn):
    row = next(r for r in _rows(conn) if r["title"] == "Computer Vision Intern")
    top = matching.top_evidence(conn, row, CV, k=3)
    assert top[0]["source"] == "Plant Disease Detector"
    assert len({t["source"] for t in top}) == len(top)


def test_evaluate_reports_cv_semantic_ranker(conn, monkeypatch, tmp_path):
    from offerpath import config, cover_letter
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cover_letter.save_cv(CV.encode(), "cv.txt")
    for r in _rows(conn):
        db.set_label(conn, r["id"], "ai-ml", 0 if r["title"] == "Marketing Intern" else 2)
    res = evaluate.evaluate(conn, "ai-ml", save=False, cv_semantic=True)
    assert res["rankers"]["cv_semantic"]["auc"] == 1.0
