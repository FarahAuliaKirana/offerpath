import io

import pytest

from offerpath import config, cv_profile
from offerpath.models import Job
from offerpath.scoring import score_job

DA_CV = """Mahasiswa S1 Statistika semester 7, Universitas Indonesia.
Pengalaman: Data Analyst intern di sebuah startup e-commerce — membuat dashboard Tableau
dan Power BI, query SQL di BigQuery, analisis A/B test dengan Python (pandas).
Skills: SQL, Excel, Google Sheets, Tableau, Power BI, Python, Statistics, Looker.
Organisasi: Divisi riset data BEM."""


def test_every_preset_loads_and_scores():
    ids = [p["id"] for p in config.list_profiles()]
    assert {"ai-ml", "data-analyst", "software-engineer", "ui-ux"} <= set(ids)
    for pid in ids:
        prefs = config.load_preferences(pid)
        assert prefs["roles"] and prefs["search"]["terms"] and prefs["goal"]["signals"]
        assert "locations" in prefs and "companies" in prefs  # inherited from base.yaml


def test_profile_changes_ranking():
    da = Job(title="Data Analyst Intern", company="Tokopedia", location="Jakarta", description="SQL, Tableau")
    ml = Job(title="Machine Learning Intern", company="Tokopedia", location="Jakarta", description="PyTorch")
    p_da, p_ai = config.load_preferences("data-analyst"), config.load_preferences("ai-ml")
    assert score_job(da, p_da)["total"] > score_job(ml, p_da)["total"]
    assert score_job(ml, p_ai)["total"] > score_job(da, p_ai)["total"]


def test_set_active_profile(monkeypatch):
    monkeypatch.delenv("OFFERPATH_PROFILE")
    config.set_active_profile("ui-ux")
    assert config.active_profile() == "ui-ux"
    with pytest.raises(KeyError):
        config.set_active_profile("nope")


def test_heuristic_cv_picks_data_analyst_preset():
    profile, method = cv_profile.generate_profile(DA_CV, use_llm=False)
    assert method == "heuristic"
    assert profile["profile"]["looking_for"] == "internship"
    assert "tableau" in profile["my_skills"] and "sql" in profile["my_skills"]
    assert profile["roles"][0]["label"] == "Data Analyst"


def test_llm_profile_is_built_safely(monkeypatch):
    fake = cv_profile.CVProfile(
        profile_label="Data Analyst (dari CV)", summary="Menuju analytics engineer.", looking_for="internship",
        target_roles=[cv_profile.RoleTarget(label="Data Analyst", keywords=["data analyst", "bi (analyst)"], fit=1.4)],
        exclude_keywords=["sales"], skills=["SQL", "Tableau"], search_terms=["Data Analyst intern"],
        goal_label="Bonus karier data",
        goal_signals=[cv_profile.GoalSignal(label="Cloud", keywords=["bigquery"], points=3)])
    monkeypatch.setattr(cv_profile, "extract_with_llm", lambda text, goal="": fake)
    profile, method = cv_profile.generate_profile(DA_CV, use_llm=True)
    assert method == "gemini"
    assert profile["roles"][0]["fit"] == 1.0                      # clamped
    assert profile["roles"][0]["pattern"] == r"bi \(analyst\)|data analyst"  # escaped, never raw regex
    assert profile["goal"]["signals"][0]["points"] == 1.0         # normalised
    path = config.save_user_profile("data analyst dari cv", profile)
    assert path.parent == config.user_profile_dir()
    prefs = config.load_preferences(path.stem)
    s = score_job(Job(title="BI (Analyst) Intern", company="X", location="Bekasi", description="BigQuery"), prefs)
    assert s["parts"]["role_fit"]["score"] == 30 and s["parts"]["goal_bonus"]["score"] == 10


def test_llm_failure_falls_back(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("quota")
    monkeypatch.setattr(cv_profile, "extract_with_llm", boom)
    _, method = cv_profile.generate_profile(DA_CV, use_llm=True)
    assert method.startswith("heuristic (LLM gagal")


def test_full_time_profile_drops_internship_weight():
    cv = cv_profile.CVProfile(profile_label="SWE", summary="", looking_for="full_time", target_roles=[],
                              exclude_keywords=[], skills=["go"], search_terms=["Backend Engineer"],
                              goal_label="Bonus", goal_signals=[])
    p = cv_profile.build_profile(cv, "software-engineer")
    assert p["weights"]["internship"] == 0 and p["non_internship_multiplier"] == 1.0
    assert p["roles"]  # inherited from the preset


def test_read_cv_formats():
    import docx
    d = docx.Document()
    for line in DA_CV.splitlines():
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    assert "Tableau" in cv_profile.read_cv(buf.getvalue(), "cv.docx")
    assert "Tableau" in cv_profile.read_cv(DA_CV.encode(), "cv.txt")
    with pytest.raises(ValueError):
        cv_profile.read_cv(b"too short", "cv.txt")
