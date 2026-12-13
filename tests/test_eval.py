import math

import pytest

from offerpath import db, evaluate
from offerpath.models import Job
from offerpath.scoring import score_job

TITLES = ["AI Engineer Intern", "Machine Learning Intern", "Data Scientist Intern", "Data Analyst Intern",
          "Backend Engineer Intern", "Marketing Intern", "Senior ML Engineer", "Account Executive",
          "Computer Vision Intern", "HR Intern", "LLM Engineer Intern", "Finance Intern"]
CITIES = ["Jakarta", "Bekasi", "Surabaya", "Bandung"]


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    for i in range(60):
        job = Job(title=TITLES[i % len(TITLES)], company=f"Co{i}", location=CITIES[i % len(CITIES)],
                  description="Python, PyTorch, uang saku" if i % 2 else "Excel, komunikasi")
        db.upsert_job(c, job, score_job(job))
    return c


def test_metrics_reference_values():
    assert evaluate.ndcg_at_k([2, 1, 0], 3) == 1.0
    assert evaluate.ndcg_at_k([0, 0, 0], 3) == 0.0
    worst = evaluate.ndcg_at_k([0, 1, 2], 3)
    assert math.isclose(worst, (1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3)))
    assert evaluate.precision_at_k([2, 0, 1, 0], 2) == 0.5
    assert evaluate.roc_auc([3, 2, 1], [1, 0, 0]) == 1.0
    assert evaluate.roc_auc([1, 1], [1, 0]) == 0.5  # ties count half
    assert evaluate.roc_auc([1, 2], [0, 0]) is None


def test_queue_is_stratified_and_stable(conn):
    first = [r["id"] for r in evaluate.label_queue(conn, "ai-ml", 10)]
    assert first == [r["id"] for r in evaluate.label_queue(conn, "ai-ml", 10)]  # deterministic
    for jid in first:
        db.set_label(conn, jid, "ai-ml", 1, "test")
    cov = evaluate.label_coverage(conn, "ai-ml")
    assert [c["labeled"] for c in cov] == [2, 2, 2, 2, 2]  # even across score quintiles
    assert not set(first) & {r["id"] for r in evaluate.label_queue(conn, "ai-ml", 50)}


def test_labels_are_per_profile_and_validated(conn):
    jid = evaluate.label_queue(conn, "ai-ml")[0]["id"]
    db.set_label(conn, jid, "ai-ml", 2)
    assert db.labels_for(conn, "ai-ml") == {jid: 2} and db.labels_for(conn, "ui-ux") == {}
    db.set_label(conn, jid, "ai-ml", 0)  # relabel overwrites
    assert db.labels_for(conn, "ai-ml") == {jid: 0}
    with pytest.raises(ValueError):
        db.set_label(conn, jid, "ai-ml", 3)
    with pytest.raises(KeyError):
        db.set_label(conn, "missing", "ai-ml", 1)
    db.set_label(conn, jid, "ai-ml", None)
    assert db.labels_for(conn, "ai-ml") == {}


def _label_like_a_human(conn):
    for r in conn.execute("SELECT id, title FROM jobs"):
        t = r["title"].lower()
        g = 2 if any(w in t for w in ("ai ", "machine", "llm", "vision", "scientist")) and "intern" in t \
            else 1 if "data" in t or "backend" in t else 0
        db.set_label(conn, r["id"], "ai-ml", g, "test")


def test_rules_beat_random_and_ablation_is_consistent(conn):
    _label_like_a_human(conn)
    res = evaluate.evaluate(conn, "ai-ml", embeddings=False)
    r = res["rankers"]
    assert res["n"] == 60 and {"rules", "role_only", "tfidf", "recency", "random"} <= set(r)
    assert r["rules"]["ndcg"] > r["random"]["ndcg"] and r["rules"]["auc"] > 0.8
    lo, hi = r["rules"]["ndcg_ci"]
    assert 0 <= lo <= hi <= 1
    assert set(res["ablation"]) >= {"role_fit", "location", "goal_bonus"}
    assert len(db.eval_runs(conn, "ai-ml")) == 1
    assert "| rules |" in evaluate.to_markdown(res)


def test_retotal_matches_rescoring():
    """Ablation re-totals a breakdown instead of re-scoring; both must agree."""
    from copy import deepcopy
    from offerpath.config import load_preferences

    prefs = load_preferences("ai-ml")
    for job in [Job(title="Senior ML Engineer", company="X", location="Singapore", description="pytorch"),
                Job(title="AI Engineer Intern", company="Gojek", location="Jakarta", description="LLM, uang saku")]:
        b = score_job(job, prefs)
        p = deepcopy(prefs)
        p["weights"]["location"] = 0
        assert math.isclose(evaluate._without(b, drop={"location"}), score_job(job, p)["total"], abs_tol=0.3)


def test_embedding_ranker_uses_cache(conn, monkeypatch):
    _label_like_a_human(conn)
    calls = []

    def fake_embed(texts):
        calls.append(len(texts))
        return [[float("intern" in t.lower()), float("ai" in t.lower()), 1.0] for t in texts]
    monkeypatch.setattr(evaluate, "_embed_texts", fake_embed)
    evaluate.evaluate(conn, "ai-ml", embeddings=True, save=False)
    evaluate.evaluate(conn, "ai-ml", embeddings=True, save=False)
    assert calls == [60, 1, 1]  # jobs embedded once, then only the profile query
    res = evaluate.evaluate(conn, "ai-ml", embeddings=True, save=False)
    assert "embedding" in res["rankers"]


def test_csv_round_trip(conn):
    sheet = evaluate.export_label_sheet(conn, "ai-ml", 5)
    assert sheet.startswith("\ufeffjob_id;label;")
    lines = sheet.lstrip("\ufeff").splitlines()
    filled = [lines[0]] + [ln.replace(";;", ";2;", 1) for ln in lines[1:3]] + lines[3:] + ["missing;1;x;y;;;;"]
    res = evaluate.import_label_sheet(conn, "ai-ml", "\n".join(filled))
    assert res["saved"] == 2 and res["skipped"] == 3 and len(res["errors"]) == 1


def test_eval_api(tmp_path):
    from fastapi.testclient import TestClient
    from offerpath.api import app

    app.state.db_path = tmp_path / "e.db"
    c = db.connect(app.state.db_path)
    job = Job(title="AI Engineer Intern", company="Gojek", location="Jakarta", description="LLM")
    db.upsert_job(c, job, score_job(job))
    c.close()
    client = TestClient(app)
    q = client.get("/eval/queue").json()
    assert q[0]["id"] == job.fingerprint and "score" not in q[0]
    assert client.put(f"/jobs/{job.fingerprint}/label", json={"label": 2}).status_code == 204
    assert client.put(f"/jobs/{job.fingerprint}/label", json={"label": 5}).status_code == 422
    assert client.put("/jobs/nope/label", json={"label": 1}).status_code == 404
    assert client.post("/eval").json()["n"] == 1
    del app.state.db_path


def test_dev_test_split(conn):
    ids = [r["id"] for r in evaluate.label_queue(conn, "ai-ml", 4)]
    db.set_label(conn, ids[0], "ai-ml", 2)
    db.set_label(conn, ids[1], "ai-ml", 0)
    assert db.freeze_dev_set(conn, "ai-ml") == 2
    db.set_label(conn, ids[2], "ai-ml", 1)
    db.set_label(conn, ids[0], "ai-ml", 1)  # relabel stays in dev
    assert db.split_counts(conn, "ai-ml")["dev"] == {0: 1, 1: 1, 2: 0}
    assert db.split_counts(conn, "ai-ml")["test"] == {0: 0, 1: 1, 2: 0}
    assert [r["id"] for r in db.labeled_jobs(conn, "ai-ml", "test")] == [ids[2]]
    assert db.label_split(conn, "ui-ux") == "dev"  # split mode is per profile


def test_baseline_v1_is_compared(conn):
    _label_like_a_human(conn)
    res = evaluate.evaluate(conn, "ai-ml", embeddings=False, save=False)
    assert "rules_v1" in res["rankers"] and res["rankers"]["rules"]["auc_ci"]
    assert res["split"] == "all"


def test_old_database_gets_split_column(tmp_path):
    import sqlite3
    p = tmp_path / "old.db"
    old = sqlite3.connect(p)
    old.execute("CREATE TABLE labels (job_id TEXT, profile TEXT NOT NULL, label INTEGER NOT NULL, origin TEXT, "
                "created_at TEXT, PRIMARY KEY (job_id, profile))")
    old.execute("INSERT INTO labels VALUES ('a', 'ai-ml', 1, 'queue', 'x')")
    old.commit()
    old.close()
    c = db.connect(p)
    assert c.execute("SELECT split FROM labels").fetchone()[0] == "dev"
