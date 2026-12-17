import pytest

from offerpath import config, cover_letter as cl, db
from offerpath.models import Job
from offerpath.scoring import score_job

CV = """DINA PRATAMA
Jakarta · dina@example.com · github.com/dina

SUMMARY
Computer science student who builds machine learning services in Python. Available for a 6-month internship from January 2027.

PROJECTS
Fraud Detection API\tPython, FastAPI, XGBoost, Docker\t2026
Trained an XGBoost fraud model on 120,000 transactions and reached 0.91 ROC AUC on a held-out month.
Served the model behind a FastAPI endpoint in Docker with p95 latency under 40 ms.
Plant Disease Detector\tPython, PyTorch, YOLOv8\t2025
Fine-tuned a YOLOv8 detector on 3,400 leaf photos for computer vision triage in the field.

AWARDS & LEADERSHIP
Finalist, National Data Science Competition 2025
"""


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    for title, company, desc in [
        ("Machine Learning Intern", "Tokopedia", "Build fraud models with Python, XGBoost and FastAPI. Kubernetes a plus."),
        ("Computer Vision Intern", "Bukalapak", "Object detection with PyTorch for product photos."),
    ]:
        job = Job(title=title, company=company, location="Jakarta", description=desc)
        db.upsert_job(c, job, score_job(job))
    return c


def _job(conn, title):
    return conn.execute("SELECT * FROM jobs WHERE title = ?", (title,)).fetchone()


def test_parse_cv_splits_projects_into_citable_evidence():
    ev = cl.parse_cv(CV)
    projects = [e for e in ev if e.kind == "project"]
    assert {e.source for e in projects} == {"Fraud Detection API", "Plant Disease Detector"}
    assert all(e.id.startswith("B") for e in ev) and len({e.id for e in ev}) == len(ev)
    assert any(e.kind == "summary" for e in ev) and any(e.kind == "award" for e in ev)


def test_retrieval_follows_the_job(conn):
    ev = cl.parse_cv(CV)
    cv_job = _job(conn, "Computer Vision Intern")
    top = cl.retrieve(ev, f"{cv_job['title']} {cv_job['description']}", k=1)
    assert top[0].source == "Plant Disease Detector"  # YOLO expands to "computer vision / object detection"


def test_template_letter_is_faithful_and_names_the_company(conn):
    res = cl.generate(conn, _job(conn, "Machine Learning Intern")["id"], use_llm=False, cv=CV, save=True)
    assert res["method"] == "template" and res["report"]["passed"], res["report"]
    assert "Tokopedia" in res["letter"] and "Kubernetes" not in res["letter"]  # job asks for it, CV lacks it
    assert conn.execute("SELECT COUNT(*) FROM cover_letters").fetchone()[0] == 1


@pytest.mark.parametrize("bad, kind", [
    ("I deployed it on Kubernetes at Tokopedia.", "unsupported_skill"),
    ("I trained it on 500,000 transactions for Tokopedia.", "unsupported_number"),
    ("I would love to join Bukalapak and Tokopedia.", "wrong_company"),
    ("I would love to join your team.", "missing_company"),
])
def test_checker_flags_each_failure_type(conn, bad, kind):
    report = cl.check(bad, CV, _job(conn, "Machine Learning Intern"), cl.other_companies(conn))
    assert kind in {i["type"] for i in report["issues"]}


def test_checker_accepts_supported_claims_and_aliases(conn):
    ok = ("At Tokopedia I would build on my XGBoost model (0.91 ROC AUC on 120,000 transactions) "
          "and my PyTorch computer vision work. Postgres-free, golang-free.")
    report = cl.check(ok.replace(" Postgres-free, golang-free.", ""), CV, _job(conn, "Machine Learning Intern"),
                      cl.other_companies(conn))
    assert report["passed"], report


def test_quoted_job_title_is_not_a_skill_claim(conn):
    job = dict(_job(conn, "Machine Learning Intern"))
    job["title"] = "Software Engineer, Payment Rails"
    letter = "I would like to apply for the Software Engineer, Payment Rails role at Tokopedia."
    assert cl.check(letter, CV, job, [])["passed"]


def test_bad_citation_and_llm_repair(conn, monkeypatch):
    drafts = iter(["I used Kubernetes at Tokopedia [B99].", "I built a FastAPI service for fraud at Tokopedia [B2]."])
    monkeypatch.setattr(cl, "llm_letter", lambda *a, **k: next(drafts))
    res = cl.generate(conn, _job(conn, "Machine Learning Intern")["id"], use_llm=True, cv=CV, save=False)
    assert res["method"] == "gemini+repair" and res["report"]["passed"]
    assert "[B2]" not in res["letter"]  # citations are stripped for the user

    first = cl.check("I used Kubernetes at Tokopedia [B99].", CV, _job(conn, "Machine Learning Intern"), [],
                     {e.id for e in cl.parse_cv(CV)})
    assert {"bad_citation", "unsupported_skill"} <= {i["type"] for i in first["issues"]}


def test_llm_failure_falls_back_to_template(conn, monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("quota")
    monkeypatch.setattr(cl, "llm_letter", boom)
    res = cl.generate(conn, _job(conn, "Machine Learning Intern")["id"], use_llm=True, cv=CV, save=False)
    assert res["method"] == "template" and res["notes"] and res["report"]["passed"]


def test_guardrail_eval_reports_recall_and_false_positives(conn):
    res = cl.guardrail_eval(conn, cv=CV, n_jobs=10)
    assert res["n_letters"] == 2 and res["false_positive_rate"] == 0
    assert set(res["recall"]) == set(cl.MUTATIONS) and all(v == 1 for v in res["recall"].values())


def test_cv_is_stored_under_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cl.save_cv(CV.encode(), "cv.txt")
    assert cl.cv_path() == tmp_path / "cv.txt" and "Fraud Detection API" in cl.load_cv()
