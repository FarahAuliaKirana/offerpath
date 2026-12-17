"""Generate a search profile from a CV.

Flow: CV (PDF / DOCX / TXT) → plain text → structured `CVProfile` → profile YAML.

- With GEMINI_API_KEY: Gemini reads the CV and returns a `CVProfile` through a JSON
  response schema (target roles + title keywords, skills, search terms, career goal).
- Without a key, or if the call fails: a deterministic fallback matches a skills
  vocabulary and picks the closest preset profile.

The LLM never writes regex: it returns plain keywords, which are escaped and joined
here, so a bad model answer can't break scoring. Personal data (name, contacts,
address) is explicitly excluded from the output; generated profiles are stored
under data/profiles/, which is gitignored.
"""
from __future__ import annotations

import io
import os
import re
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from .config import PRESET_DIR, list_profiles, load_preferences

# --------------------------------------------------------------- CV → text
MAX_CV_CHARS = 15_000


def read_cv(data: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    elif name.endswith(".docx"):
        import docx

        d = docx.Document(io.BytesIO(data))
        cells = [c.text for t in d.tables for row in t.rows for c in row.cells]
        text = "\n".join([p.text for p in d.paragraphs] + cells)
    else:
        text = data.decode("utf-8", errors="ignore")
    # Keep tabs and double spaces: they separate a project name from its tech list.
    text = re.sub(r"[ \t]*\t[ \t]*", "\t", text)
    text = re.sub(r" {3,}", "  ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 80:
        raise ValueError("Teks CV terlalu sedikit — kemungkinan PDF hasil scan (gambar). Coba DOCX atau TXT.")
    return text[:MAX_CV_CHARS]


# ---------------------------------------------------------------- schema
class RoleTarget(BaseModel):
    label: str = Field(description="Short role family name, e.g. 'Data Analyst'")
    keywords: list[str] = Field(description="2-6 lowercase phrases that appear in matching JOB TITLES, "
                                            "e.g. ['data analyst', 'business intelligence', 'bi analyst']")
    fit: float = Field(description="How well this role fits the candidate, 0.3 to 1.0")


class GoalSignal(BaseModel):
    label: str = Field(description="Short label in Indonesian, e.g. 'Stack cloud modern'")
    keywords: list[str] = Field(description="Lowercase phrases to look for in a job description")
    points: float = Field(description="Weight 0.1 to 0.4; all signals together should sum to about 1.0")


class CVProfile(BaseModel):
    profile_label: str = Field(description="Profile name, e.g. 'Data Analyst (dari CV)'. No personal names.")
    summary: str = Field(description="One sentence in Indonesian describing the target direction. No personal data.")
    looking_for: Literal["internship", "full_time"] = Field(
        description="'internship' for students / fresh graduates seeking an internship, else 'full_time'")
    target_roles: list[RoleTarget] = Field(description="3-7 role families, best fit first")
    exclude_keywords: list[str] = Field(description="Lowercase title phrases for roles to ignore, e.g. 'sales'")
    skills: list[str] = Field(description="10-25 lowercase hard skills and tools actually shown in the CV")
    search_terms: list[str] = Field(description="4-8 job-board queries; for internships add 'intern' or "
                                                "use Indonesian 'magang', e.g. 'Data Analyst intern'")
    goal_label: str = Field(description="Indonesian name of the career-goal bonus, e.g. 'Bonus karier data'")
    goal_signals: list[GoalSignal] = Field(description="3-5 signals that move this candidate toward their goal")


PROMPT = """You are a career coach building a job-search profile from a CV.
Infer the roles this person is realistically qualified for and should target next,
the hard skills they demonstrably have, and good job-board search queries.
Job market: Indonesia (queries may be English or Indonesian).
{goal_line}
Rules:
- Never output the person's name, e-mail, phone, address or any other personal data.
- Keywords must be plain lowercase phrases (no regex), as they would appear in job titles/descriptions.
- Only list skills that the CV actually shows.

CV:
\"\"\"{cv}\"\"\""""


def extract_with_llm(cv_text: str, goal: str = "") -> CVProfile:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    goal_line = f"The candidate's stated career goal: {goal.strip()}" if goal.strip() else ""
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        contents=PROMPT.format(cv=cv_text, goal_line=goal_line),
        config={"response_mime_type": "application/json", "response_schema": CVProfile},
    )
    return resp.parsed if isinstance(resp.parsed, CVProfile) else CVProfile.model_validate_json(resp.text)


# ------------------------------------------------------- heuristic fallback
SKILL_VOCAB = [
    # data / AI
    "python", "sql", "rstudio", "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "keras", "langchain",
    "langgraph", "llm", "rag", "nlp", "computer vision", "opencv", "machine learning", "deep learning",
    "statistics", "excel", "google sheets", "tableau", "power bi", "looker", "bigquery", "spark", "airflow",
    "dbt", "data visualization", "matlab", "hugging face",
    # software
    "javascript", "typescript", "react", "next.js", "vue", "node.js", "express.js", "django", "flask", "fastapi",
    "laravel", "php", "java", "kotlin", "swift", "flutter", "dart", "golang", "c++", "c#", "rest api", "graphql",
    "postgres", "postgresql", "mysql", "mongodb", "redis", "docker", "kubernetes", "aws", "gcp", "azure",
    "git", "linux", "ci/cd",
    # design / product
    "figma", "adobe xd", "illustrator", "photoshop", "prototyping", "wireframe", "user research",
    "usability testing", "design system", "html", "css",
    # other
    "iot", "arduino", "streamlit", "jira", "agile", "scrum",
]


def _has(word: str, text: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9+#])", text) is not None


def extract_heuristic(cv_text: str) -> tuple[CVProfile, str]:
    """Pick the preset whose roles and skills best match the CV. Returns (profile, preset_id)."""
    low = cv_text.lower()
    skills = [s for s in SKILL_VOCAB if _has(s, low)]
    best_id, best_score = "ai-ml", -1.0
    for p in (x for x in list_profiles() if not x["custom"]):
        prefs = load_preferences(p["id"])
        role_hits = sum(len(re.findall(r["pattern"], low, re.I)) for r in prefs["roles"])
        skill_hits = sum(_has(s, low) for s in prefs["my_skills"])
        score = role_hits + 2 * skill_hits
        if score > best_score:
            best_id, best_score = p["id"], score
    preset = yaml.safe_load((PRESET_DIR / f"{best_id}.yaml").read_text(encoding="utf-8"))
    intern = bool(re.search(r"mahasiswa|student|undergraduate|s1\b|bachelor|semester|fresh grad|magang|intern",
                            low))
    cv = CVProfile(
        profile_label=f"{preset['profile']['label']} (dari CV)",
        summary=f"Profil otomatis berdasarkan kecocokan CV dengan preset {preset['profile']['label']}.",
        looking_for="internship" if intern else "full_time",
        target_roles=[], exclude_keywords=[], skills=skills or preset.get("my_skills", []),
        search_terms=preset["search"]["terms"], goal_label=preset.get("goal", {}).get("label", "Bonus"),
        goal_signals=[],
    )
    return cv, best_id


# ----------------------------------------------------- CVProfile → profile
def _pattern(keywords: list[str]) -> str:
    kws = sorted({k.strip().lower() for k in keywords if k and k.strip()}, key=lambda k: (-len(k), k))
    pattern = "|".join(re.escape(k).replace(r"\ ", " ") for k in kws)
    re.compile(pattern)  # always valid: every keyword is escaped
    return pattern


def build_profile(cv: CVProfile, preset_id: str | None = None) -> dict:
    """Turn a CVProfile into the profile YAML structure. With `preset_id` (heuristic
    path) the role/goal rules are inherited from that preset."""
    base = yaml.safe_load((PRESET_DIR / f"{preset_id}.yaml").read_text(encoding="utf-8")) if preset_id else {}
    roles = [{"pattern": _pattern(r.keywords), "fit": round(min(max(r.fit, 0.3), 1.0), 2), "label": r.label}
             for r in cv.target_roles if _pattern(r.keywords)] or base.get("roles", [])
    total_pts = sum(max(g.points, 0) for g in cv.goal_signals) or 1
    signals = [{"pattern": _pattern(g.keywords), "points": round(max(g.points, 0) / max(total_pts, 1), 2),
                "label": g.label} for g in cv.goal_signals if _pattern(g.keywords)] \
        or base.get("goal", {}).get("signals", [])
    profile = {
        "profile": {"label": cv.profile_label, "description": cv.summary, "generated_from": "cv",
                    "looking_for": cv.looking_for},
        "search": {"terms": cv.search_terms[:8]},
        "roles": roles,
        "role_exclude": _pattern(cv.exclude_keywords) or base.get("role_exclude", ""),
        "my_skills": [s.lower() for s in cv.skills][:30],
        "goal": {"label": cv.goal_label, "signals": signals},
    }
    if base.get("careers"):
        profile["careers"] = base["careers"]
    if cv.looking_for == "full_time":
        # Not looking for an internship: drop the internship component and its penalty.
        profile["weights"] = {"internship": 0, "role_fit": 40}
        profile["non_internship_multiplier"] = 1.0
    return profile


def generate_profile(cv_text: str, goal: str = "", use_llm: bool | None = None) -> tuple[dict, str]:
    """Return (profile dict, method)."""
    if use_llm is None:
        use_llm = bool(os.getenv("GEMINI_API_KEY"))
    if use_llm:
        try:
            return build_profile(extract_with_llm(cv_text, goal)), "gemini"
        except Exception as e:  # quota / network / schema error → deterministic fallback
            method = f"heuristic (LLM gagal: {type(e).__name__})"
    else:
        method = "heuristic"
    cv, preset = extract_heuristic(cv_text)
    return build_profile(cv, preset), method
