import pytest

from offerpath import db, dedupe
from offerpath.models import Job
from offerpath.scoring import score_job


def J(title, company="GoTo Group", location="Jakarta"):
    return {"title": title, "company": company, "location": location}


@pytest.mark.parametrize("a, b", [
    (J("Data Scientist Intern - KYC"), J("GoTo Financial - Data Scientist Intern - KYC")),
    (J("Manufacture Digitalization Intern #2", "Siemens"), J("Manufacture Digitalization Intern", "Siemens")),
    (J("Software Engineer", location="South Jakarta City"), J("Software Engineer", location="Jakarta Metropolitan Area")),
    (J("Backend Developer  Java"), J("Backend Developer Java")),
    (J("Data Analyst Internship"), J("Data Analyst Intern (Remote)")),
    (J("Data Analyst Intern", "PT Shopee Indonesia"), J("Data Analyst Intern", "Shopee")),
    (J("Machine Learning Enginer"), J("Machine Learning Engineer")),          # one typo
    (J("ML Intern", location=""), J("ML Intern", location="Bandung")),         # location not stated
    # One Bangkok-based req that LinkedIn lists in two Indonesian cities, title words reordered
    (J("Principal Platform Engineer, Backend (Bangkok based, Relocation provided)", "Agoda", "Jakarta"),
     J("Principal Backend Engineer, Engineering Platform (Bangkok based, Relocation provided)", "Agoda", "Bandung")),
])
def test_same_opening(a, b):
    assert dedupe.is_duplicate(a, b)


@pytest.mark.parametrize("a, b", [
    (J("Lead Data Scientist - Lending"), J("Senior Data Scientist - Lending")),      # seniority
    (J("Senior Data Scientist - Lending"), J("Senior Data Scientist - Payments")),  # team
    (J("Backend Developer"), J("Backend Java Developer")),                          # Java is a skill
    (J("Applied AI Architect"), J("Applied AI Architect - West")),                   # region req
    (J("Software Engineer", location="Jakarta"), J("Software Engineer", location="Bandung")),
    (J("Software Engineer, Internship", "Palantir", "New York, NY"), J("Software Engineer, Internship", "Palantir", "Denver, CO")),
    (J("Data Analyst Intern"), J("Data Analyst Intern", "Tokopedia")),
    (J("Staff Engineer (Bangkok based)", "Agoda", "Jakarta"), J("Staff Engineer (Singapore based)", "Agoda", "Jakarta")),
])
def test_different_openings(a, b):
    assert not dedupe.is_duplicate(a, b)


def test_work_city_prefers_the_city_named_in_the_title():
    assert dedupe.work_city("Backend Engineer | Bangkok based, Relocation provided", "Jakarta") == "bangkok"
    assert dedupe.work_city("Backend Engineer", "Jakarta Selatan") == "jakarta"


def test_city_key_reads_indonesian_spellings():
    assert dedupe.city_key("Setiabudi, Jakarta Selatan, DKI Jakarta") == "jakarta"
    assert dedupe.city_key("Kota Tangerang Selatan, Banten") == "tangerang"
    assert dedupe.city_key("Remote") == "remote"
    assert dedupe.city_key("") is None


def test_insert_merges_into_the_existing_record():
    conn = db.connect(":memory:")
    first = Job(title="Data Scientist Intern - KYC", company="GoTo Group", location="Jakarta",
                source="linkedin", description="short")
    second = Job(title="GoTo Financial - Data Scientist Intern - KYC", company="GoTo Group",
                 location="South Jakarta", source="careers", description="a much longer description")
    assert db.upsert_job(conn, first, score_job(first)) is True
    assert db.upsert_job(conn, second, score_job(second)) is False
    rows = conn.execute("SELECT id, sources, description FROM jobs").fetchall()
    assert len(rows) == 1 and rows[0]["id"] == first.fingerprint
    assert rows[0]["sources"] == "careers,linkedin" and rows[0]["description"] == "a much longer description"


def test_merge_moves_tracking_and_refuses_conflicts():
    conn = db.connect(":memory:")
    a = Job(title="ML Intern", company="Tokopedia", location="Jakarta")
    b = Job(title="ML Internship", company="Tokopedia", location="Jakarta")
    c = Job(title="ML Intern (Remote)", company="Tokopedia", location="Jakarta")
    for j in (a, b, c):  # insert directly: upsert would already merge them
        conn.execute("INSERT INTO jobs (id, title, company, location, sources, first_seen) VALUES (?,?,?,?,?,?)",
                     (j.fingerprint, j.title, j.company, j.location, "x", j.fetched_at))
    db.set_status(conn, b.fingerprint, "mau_daftar")
    db.set_status(conn, c.fingerprint, "sudah_daftar")

    assert dedupe.merge(conn, a.fingerprint, b.fingerprint)        # b's application moves to a
    assert conn.execute("SELECT job_id FROM applications WHERE status='mau_daftar'").fetchone()[0] == a.fingerprint
    assert not dedupe.merge(conn, a.fingerprint, c.fingerprint)    # both tracked: left alone
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 2


def test_duplicate_pairs_keeps_the_tracked_record():
    conn = db.connect(":memory:")
    a = Job(title="ML Intern", company="Tokopedia", location="Jakarta")
    b = Job(title="ML Internship", company="Tokopedia", location="Jakarta")
    for j in (a, b):
        conn.execute("INSERT INTO jobs (id, title, company, location, sources, first_seen) VALUES (?,?,?,?,?,?)",
                     (j.fingerprint, j.title, j.company, j.location, "x", j.fetched_at))
    db.set_label(conn, b.fingerprint, "ai-ml", 2)
    assert dedupe.duplicate_pairs(conn) == [(b.fingerprint, a.fingerprint)]


def test_evaluate_counts_errors():
    rows = [
        {"pair_id": "P1", "split": "test", "label": 1, **{f"{k}_a": v for k, v in J("ML Intern").items()},
         **{f"{k}_b": v for k, v in J("ML Internship").items()}},
        {"pair_id": "P2", "split": "test", "label": 0, **{f"{k}_a": v for k, v in J("Lead DS").items()},
         **{f"{k}_b": v for k, v in J("Senior DS").items()}},
        {"pair_id": "P3", "split": "dev", "label": 1, **{f"{k}_a": v for k, v in J("Data Eng").items()},
         **{f"{k}_b": v for k, v in J("Analytics Engineer").items()}},
    ]
    res = dedupe.evaluate(rows, "test")
    m = res["matchers"]["fuzzy (this module)"]
    assert res["n"] == 2 and (m["tp"], m["fp"], m["fn"]) == (1, 0, 0)
    assert dedupe.evaluate(rows)["matchers"]["fuzzy (this module)"]["fn"] == 1


def test_read_labels_accepts_excel_csv():
    text = "pair_id;split;same_opening;title_a\nP1;dev;1;x\nP2;test;tidak;y\nP3;dev;;z\n"
    assert [(r["pair_id"], r["label"]) for r in dedupe.read_labels(text)] == [("P1", 1), ("P2", 0)]
