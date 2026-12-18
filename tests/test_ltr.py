import numpy as np
import pytest

from offerpath import db, evaluate, ltr
from offerpath.models import Job
from offerpath.scoring import score_job


def test_fit_recovers_the_feature_that_drives_labels():
    rng = np.random.default_rng(0)
    X = rng.random((200, len(ltr.FEATURES)))
    y = (X[:, 0] > 0.8).astype(int) * 2          # only role_fit matters
    w, _, _ = ltr.fit(X, y, l2=1.0)
    assert np.argmax(w) == 0 and w[0] > 3 * np.abs(w[1:]).max()


def test_monotone_constraint_keeps_signs():
    rng = np.random.default_rng(1)
    X = rng.random((200, len(ltr.FEATURES)))
    y = ((X[:, 0] - X[:, 3]) > 0.5).astype(int)  # higher pay correlates with *lower* labels here
    free, _, _ = ltr.fit(X, y, monotone=False)
    mono, _, _ = ltr.fit(X, y, monotone=True)
    assert free[3] < 0 and mono[3] == 0           # the constraint refuses a negative pay weight
    assert (mono * ltr.SIGN >= 0).all()


def test_fit_needs_two_label_values():
    with pytest.raises(ValueError):
        ltr.fit(np.ones((5, len(ltr.FEATURES))), np.zeros(5, dtype=int))


@pytest.fixture
def labeled():
    conn = db.connect(":memory:")
    good = ["Machine Learning Intern", "AI Engineer Intern", "Data Scientist Intern"]
    bad = ["Marketing Intern", "Sales Executive", "Senior Accountant", "HR Intern", "Legal Counsel"]
    for i in range(48):
        title = (good if i % 4 == 0 else bad)[i % 3]
        loc = ["Jakarta", "Bekasi", "Singapore", "Surabaya"][i % 4]
        job = Job(title=title, company=f"Co{i}", location=loc, description="Python, SQL.", url=f"https://x/{i}")
        db.upsert_job(conn, job, score_job(job))
    for r in conn.execute("SELECT id, title, location FROM jobs"):
        label = 2 if r["title"] in good and r["location"] in ("Jakarta", "Bekasi") else 0
        db.set_label(conn, r["id"], "ai-ml", label, "test")
    return conn


def test_train_stores_model_and_evaluate_reports_ltr(labeled):
    m = ltr.train(labeled, "ai-ml")
    assert ltr.load_model(labeled, "ai-ml")["w"] == m["w"]
    assert m["n_train"] == 48 and set(m["features"]) == set(ltr.FEATURES)
    res = evaluate.evaluate(labeled, "ai-ml", save=False)
    assert "ltr" in res["rankers"] and res["rankers"]["ltr"]["auc"] > 0.9
    assert "ltr_vs_rules" in res and 0 <= res["ltr_vs_rules"]["p_better"] <= 1
    assert any("dev" in n for n in res["notes"])  # warns that dev numbers are in-sample


def test_train_refuses_tiny_label_sets():
    conn = db.connect(":memory:")
    with pytest.raises(ValueError):
        ltr.train(conn, "ai-ml")
