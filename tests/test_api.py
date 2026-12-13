import pytest
from fastapi.testclient import TestClient

from offerpath import db
from offerpath.api import app
from offerpath.models import Job
from offerpath.scoring import score_job


@pytest.fixture
def client(tmp_path):
    app.state.db_path = tmp_path / "api.db"
    conn = db.connect(app.state.db_path)
    job = Job(title="Machine Learning Intern", company="Nodeflux", location="Bekasi",
              description="PyTorch, computer vision. Uang saku.")
    db.upsert_job(conn, job, score_job(job))
    conn.close()
    yield TestClient(app), job.fingerprint
    del app.state.db_path


def test_list_and_detail(client):
    c, job_id = client
    jobs = c.get("/jobs").json()
    assert jobs[0]["id"] == job_id and jobs[0]["tier"] == "tier2"
    detail = c.get(f"/jobs/{job_id}").json()
    assert detail["parts"]["location"]["reason"].startswith("Cocok")
    assert c.get("/jobs/nope").status_code == 404


def test_status_flow(client):
    c, job_id = client
    assert c.post(f"/jobs/{job_id}/status", json={"status": "sudah_daftar", "note": "x"}).status_code == 204
    assert c.post(f"/jobs/{job_id}/status", json={"status": "bogus"}).status_code == 422
    assert c.get("/applications").json()[0]["status"] == "sudah_daftar"
    assert len(c.get(f"/applications/{job_id}/events").json()) == 1


def test_ingest_post_heuristic(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    c, _ = client
    r = c.post("/posts", json={"text": "WE'RE HIRING! Data Scientist Intern di PT Prosa AI\nJakarta\nUang saku Rp 3jt"})
    assert r.status_code == 201 and r.json()["extraction"] == "heuristic"


def test_profiles_endpoints(client):
    c, _ = client
    body = c.get("/profiles").json()
    assert body["active"] == "ai-ml" and len(body["profiles"]) >= 4
    assert c.put("/profiles/active", json={"id": "nope"}).status_code == 404
    cv = ("Mahasiswa semester 6. Pengalaman membuat dashboard Tableau dan Power BI, query SQL, "
          "analisis data dengan Python pandas. Data Analyst intern di startup.").encode()
    r = c.post("/profiles/from-cv", files={"cv": ("cv.txt", cv, "text/plain")}, data={"save": "true"})
    assert r.status_code == 200 and r.json()["saved_as"]
    assert "tableau" in r.json()["profile"]["my_skills"]
