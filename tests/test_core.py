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
    # "ey" must not match "Money Startup", nor "lg" match "Algo"
    assert score_job(make(company="Money Startup"))["tier"] == "unknown"
    assert score_job(make(company="AlgoLab"))["tier"] == "unknown"
    assert score_job(make(company="EY Indonesia"))["tier"] == "tier1"


def test_promising_startup_tier2():
    assert score_job(make(company="Nodeflux"))["tier"] == "tier2"


def test_rag_not_matched_inside_words():
    s = score_job(make(title="Data Analyst Intern", description="Average storage usage dashboards"))
    assert "Stack GenAI/LLM" not in s["parts"]["goal_bonus"]["reason"]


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


def test_strip_html_handles_entity_escaped_html():
    from offerpath.sources.base import strip_html
    raw = "&lt;div class=&quot;intro&quot;&gt;&lt;p&gt;About &lt;strong&gt;us&lt;/strong&gt; &amp;amp; AI&lt;/p&gt;&lt;/div&gt;"
    assert strip_html(raw) == "About us &amp; AI" or strip_html(raw) == "About us & AI"
    assert strip_html("<p>Tom &amp; Jerry</p>") == "Tom & Jerry"


def test_location_gate_keeps_unreachable_jobs_below_local_ones():
    local = score_job(make(title="Data Engineer Intern", company="Startup Lokal", location="Jakarta",
                           description="SQL, Python"))
    for loc, flag in [("San Francisco, CA", "abroad"), ("San Francisco (remote)", "foreign_remote"),
                      ("Surabaya, Jawa Timur", "outside_area")]:
        far = score_job(make(title="AI Engineer Intern", company="OpenAI", location=loc,
                             description="LLM, PyTorch, uang saku, production, global team"))
        assert flag in far["flags"] and far["total"] < local["total"], loc
    bare = score_job(make(location="Indonesia"))
    assert "outside_area" not in bare["flags"]  # a bare country counts as "not stated"


def test_architect_is_senior_unless_intern():
    assert "senior" in score_job(make(title="AI Solutions Architect"))["flags"]
    assert "senior" not in score_job(make(title="Solution Architecture Intern"))["flags"]


def test_southeast_asia_counts_as_abroad():
    assert "foreign_remote" in score_job(make(location="Singapore (remote)", is_remote=True))["flags"]
    assert "abroad" in score_job(make(location="Kuala Lumpur, Malaysia"))["flags"]


def test_unknown_foreign_city_is_abroad_but_indonesian_cities_are_not():
    assert "foreign_remote" in score_job(make(location="São Paulo (remote)", is_remote=True))["flags"]
    assert "abroad" in score_job(make(location="Nairobi"))["flags"]
    for loc in ["Surabaya, Jawa Timur", "Kab. Bekasi", "Remote", "Penjaringan, Jakarta Utara"]:
        flags = score_job(make(location=loc))["flags"]
        assert "abroad" not in flags and "foreign_remote" not in flags, loc


def test_smartrecruiters_filters_before_fetching_details(monkeypatch):
    from offerpath.sources import careers
    calls = []

    def fake_get_json(url, **kw):
        calls.append(url)
        if url.endswith("/p1"):
            return {"jobAd": {"sections": {"jobDescription": {"text": "<p>Build ML models</p>"}}}}
        return {"totalFound": 3, "content": [
            {"id": "p1", "name": "Machine Learning Intern", "location": {"city": "Jakarta", "country": "id"},
             "experienceLevel": {"id": "internship"}, "releasedDate": "2026-12-01T00:00:00Z"},
            {"id": "p2", "name": "Machine Learning Intern", "location": {"city": "Singapore", "country": "sg"}},
            {"id": "p3", "name": "Marketing Lead", "location": {"city": "Jakarta", "country": "id"}}]}
    monkeypatch.setattr(careers, "get_json", fake_get_json)
    jobs = list(careers.fetch_boards({"smartrecruiters": {"grab": {"name": "Grab", "country": "id"}}}, r"intern"))
    assert [j.title for j in jobs] == ["Machine Learning Intern"]
    assert jobs[0].location == "Jakarta, Indonesia" and "internship" in jobs[0].description
    assert "Build ML models" in jobs[0].description
    assert sum(u.endswith(("/p1", "/p2", "/p3")) for u in calls) == 1  # details fetched only for the one that passed both filters


def test_one_failing_career_board_does_not_stop_the_others(monkeypatch):
    from offerpath import db, pipeline
    from offerpath.models import Job
    from offerpath.sources import careers

    def fake(board, company):
        if board == "slow":
            raise TimeoutError("curl: (28) timed out")
        return [Job(title="ML Intern", company=company, location="Jakarta", source="lever")]
    monkeypatch.setitem(careers.PROVIDERS, "lever", fake)
    prefs = pipeline.load_preferences()
    prefs = {**prefs, "careers": {"keep_title": "intern", "boards": {"lever": {"slow": "Slow Co", "ok": "Ok Co"}}}}
    stats = pipeline.run_fetch(db.connect(":memory:"), prefs, sources={"careers": True})
    assert stats["new"] == 1 and len(stats["errors"]) == 1 and "Slow Co" in stats["errors"][0]


@pytest.mark.parametrize("text, expected", [
    ("IDR 3000000–5000000 / month", 4_000_000), ("Rp 2.500.000", 2_500_000), ("Rp 5-7 juta", 6_000_000),
    ("3,5 juta", 3_500_000), ("IDR 60000000 / year", 5_000_000), ("Rp150.000/hari", 3_300_000),
    ("$197K – $280K", None), ("paid", None), ("uang saku", None),
])
def test_monthly_idr_parses_indonesian_pay_formats(text, expected):
    from offerpath.scoring import monthly_idr
    assert monthly_idr(text) == expected


def test_higher_pay_scores_higher_and_amountless_pay_sits_between():
    def paid_part(salary="", desc="Machine learning internship in Jakarta."):
        job = Job(title="Machine Learning Intern", company="Tokopedia", location="Jakarta",
                  salary_text=salary, description=desc)
        return score_job(job)["parts"]["paid"]["score"]
    low, mid, high = paid_part("IDR 1000000 / month"), paid_part("IDR 4000000 / month"), paid_part("IDR 9000000 / month")
    assert low < mid < high
    amountless = paid_part(desc="Paid internship with uang saku.")
    unknown = paid_part()
    assert unknown < amountless < high
    assert paid_part(desc="Benefit: uang saku Rp 6.000.000 per bulan.") > amountless  # amount found in description


def test_row_reads_like_sqlite_row():
    from offerpath.db import Row
    r = Row(("id", "score"), ("a1", 9.5))
    assert r["score"] == 9.5 and r[0] == "a1" and dict(r) == {"id": "a1", "score": 9.5} and list(r) == ["a1", 9.5]


def test_placeholders_are_translated_outside_string_literals():
    from offerpath.db import _pg_sql
    sql = "SELECT * FROM t WHERE a = ? AND b = 'what?' AND c = ?"
    assert _pg_sql(sql) == "SELECT * FROM t WHERE a = %s AND b = 'what?' AND c = %s"
    assert _pg_sql("SELECT 1 WHERE t LIKE '%intern%' AND x = ?") == "SELECT 1 WHERE t LIKE '%%intern%%' AND x = %s"


def test_literal_percent_runs_on_every_backend():
    """A LIKE '%...%' literal used to crash on Postgres (psycopg read it as a placeholder)."""
    from offerpath import db
    conn = db.connect(":memory:")
    db.upsert_job(conn, Job(title="ML Intern", company="Tokopedia", location="Jakarta"))
    n = conn.execute("SELECT COUNT(*) FROM jobs WHERE title LIKE '%Intern%' AND company = ?",
                     ("Tokopedia",)).fetchone()[0]
    assert n == 1


def test_copy_database_is_idempotent(tmp_path):
    from offerpath import db
    src = db.connect(":memory:")
    job = Job(title="ML Intern", company="Tokopedia", location="Jakarta")
    db.upsert_job(src, job, score_job(job))
    db.set_status(src, job.fingerprint, "sudah_daftar")
    db.set_label(src, job.fingerprint, "ai-ml", 2)
    dst = db.connect(tmp_path / "copy.db")
    assert db.copy_database(src, dst)["jobs"] == 1
    db.copy_database(src, dst)  # re-run adds nothing
    assert dst.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    assert db.labels_for(dst, "ai-ml") == {job.fingerprint: 2}
    db.set_status(dst, job.fingerprint, "tes_online")  # serial ids keep working after the copy
    assert dst.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
