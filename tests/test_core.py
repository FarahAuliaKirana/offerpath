from datetime import date, timedelta

import pytest

from offerpath import db, pipeline
from offerpath.models import Job
from offerpath.scoring import score_job
from offerpath.sources.social import parse_post


def make(**kw):
    base = dict(title="AI Engineer Intern", company="Tokopedia", location="Jakarta, Indonesia",
                description="Build LLM + RAG features with Python and PyTorch. Paid internship, uang saku.")
    return Job(**{**base, **kw})


def test_ideal_job_scores_high():
    s = score_job(make())
    assert s["total"] >= 85
    assert s["tier"] == "tier1" and s["paid"] == "paid"
    assert "not_internship" not in s["flags"]


def test_location_priority_bekasi_over_bandung():
    assert score_job(make(location="Cikarang, Bekasi"))["total"] > score_job(make(location="Bandung"))["total"]


def test_unpaid_and_senior_are_penalised():
    unpaid = score_job(make(description="Unpaid internship, LLM project"))
    assert unpaid["paid"] == "unpaid" and "unpaid" in unpaid["flags"]
    senior = score_job(make(title="Senior Machine Learning Engineer"))
    assert "senior" in senior["flags"] and senior["total"] < score_job(make())["total"] / 2


def test_short_company_names_need_word_boundary():
    # "ey" tidak boleh cocok dengan "Money Startup"; "lg" tidak dengan "Algo"
    assert score_job(make(company="Money Startup"))["tier"] == "unknown"
    assert score_job(make(company="AlgoLab"))["tier"] == "unknown"
    assert score_job(make(company="EY Indonesia"))["tier"] == "tier1"


def test_promising_startup_tier2():
    assert score_job(make(company="Nodeflux"))["tier"] == "tier2"


def test_rag_not_matched_inside_words():
    s = score_job(make(title="Data Analyst Intern", description="Average storage usage dashboards"))
    assert "Stack GenAI/LLM" not in s["parts"]["sv_runway_bonus"]["reason"]


def test_heuristic_social_parse():
    post = """🚀 WE'RE HIRING! Machine Learning Intern
di PT Nodeflux Teknologi
📍 Jakarta (Hybrid)
💰 Uang saku Rp 3.000.000/bulan
Kirim CV ke hr@nodeflux.id"""
    job, ex, method = parse_post(post, use_llm=False)
    assert method == "heuristic"
    assert "Machine Learning Intern" in job.title
    assert "Nodeflux" in job.company
    assert job.location.lower().startswith("jakarta")
    assert "3.000.000" in job.salary_text
    assert ex.apply_link == "hr@nodeflux.id"


def test_heuristic_company_on_title_line():
    post = "OPEN RECRUITMENT! AI Engineer Intern di PT Glair AI\nLokasi: Jakarta (Hybrid)\nUang saku Rp 4.000.000 / bulan"
    job, _, _ = parse_post(post, use_llm=False)
    assert job.title == "AI Engineer Intern"
    assert job.company == "PT Glair AI"
    assert job.salary_text.lower().startswith("rp 4.000.000") or "4.000.000" in job.salary_text


@pytest.fixture
def conn():
    return db.connect(":memory:")


def test_dedupe_merges_sources(conn):
    assert db.upsert_job(conn, make(source="linkedin"), score_job(make())) is True
    assert db.upsert_job(conn, make(source="google", description="longer " * 50), score_job(make())) is False
    row = conn.execute("SELECT * FROM jobs").fetchall()
    assert len(row) == 1 and row[0]["sources"] == "google,linkedin"


def test_status_flow_and_reminders(conn):
    job = make()
    db.upsert_job(conn, job, score_job(job))
    nxt, due = pipeline.default_next_action("sudah_daftar")
    db.set_status(conn, job.fingerprint, "sudah_daftar", "via LinkedIn Easy Apply", nxt, due)
    db.set_status(conn, job.fingerprint, "interview_hr", "jadwal Senin")
    app = db.list_applications(conn)[0]
    assert app["status"] == "interview_hr" and app["applied_at"]
    assert len(db.events_for(conn, job.fingerprint)) == 2
    # Lewat tanggal follow-up → muncul di reminders
    later = date.today() + timedelta(days=30)
    assert any(r["job_id"] == job.fingerprint for r in pipeline.reminders(conn, later))
    with pytest.raises(ValueError):
        db.set_status(conn, job.fingerprint, "bukan_status")


def test_non_tech_titles_excluded_even_with_ai_word():
    s = score_job(make(title="Account Executive, AI Native", company="Anthropic", location="San Francisco"))
    assert s["parts"]["role_fit"]["score"] == 0 and "off_target_role" in s["flags"]


def test_glints_location_and_dealls_term(monkeypatch):
    from offerpath.sources import indonesia
    loc = indonesia._glints_location({"location": {"formattedName": "Tebet", "parents": [
        {"formattedName": "Jakarta Selatan"}, {"formattedName": "Jakarta Selatan"}]}})
    assert loc == "Tebet, Jakarta Selatan"
    seen = {}
    monkeypatch.setattr(indonesia, "get_json", lambda url: seen.setdefault("url", url) and {"data": {"docs": []}})
    list(indonesia.dealls("Data Scientist intern", "Indonesia", 5))
    assert "search=Data+Scientist&" in seen["url"] + "&"


def test_foreign_remote_capped_and_fulltime_ranks_below_intern():
    us = score_job(make(location="San Francisco (remote)"))
    assert us["parts"]["location"]["reason"] == "Remote tapi berbasis luar negeri"
    assert score_job(make(location="Remote, Indonesia"))["total"] > us["total"]
    staff = score_job(make(title="Staff Machine Learning Engineer", description="Build LLM systems"))
    assert "senior" in staff["flags"] and "not_internship" in staff["flags"]
    assert score_job(make())["total"] > score_job(make(title="Machine Learning Engineer", description="LLM"))["total"]


def test_internal_and_international_are_not_internships():
    s = score_job(make(title="Machine Learning Engineer", description="Build internal tools for international teams"))
    assert "not_internship" in s["flags"]
    abroad = score_job(make(location="New York, NY"))
    assert "abroad" in abroad["flags"] and abroad["total"] < score_job(make())["total"]
