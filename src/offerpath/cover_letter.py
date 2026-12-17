"""Evidence-grounded cover letters with a faithfulness guardrail.

1. The CV is split into evidence items (project bullets, summary, awards), each with an id.
2. The items most relevant to the job description are retrieved (TF-IDF overlap,
   at most two per project so one project can't fill the letter).
3. A draft is written from those items only:
   - with GEMINI_API_KEY, Gemini writes it and must cite [B#] after every claim;
   - without a key, a template stitches the evidence sentences together verbatim.
4. `check()` audits every draft, whoever wrote it:
   - unsupported_skill   a technology the CV never mentions
   - unsupported_number  a figure that is in neither the CV nor the job post
   - wrong_company       another company's name (copy-paste across applications)
   - missing_company     the target company isn't named
   - bad_citation        a [B#] that doesn't exist
   An LLM draft that fails gets one repair attempt with the issues fed back.

`guardrail_eval()` measures the checker by mutation testing: it injects each failure
type into clean letters and reports the detection rate per type and the false-positive
rate on the clean ones.
"""
from __future__ import annotations

import json
import os
import random
import re
import sqlite3
from dataclasses import dataclass

from pydantic import BaseModel

from . import config, db
from .cv_profile import SKILL_VOCAB, read_cv
from .evaluate import _tokens

# Technologies the checker knows about. A letter may only name the ones the CV supports.
TECH_VOCAB = sorted(set(SKILL_VOCAB) | {
    "terraform", "kafka", "hadoop", "snowflake", "elasticsearch", "rabbitmq", "grpc", "rust", "scala", "ruby",
    "rails", "angular", "svelte", "jax", "onnx", "triton", "cuda", "mlflow", "kubeflow", "sagemaker", "vertex ai",
    "llama", "mistral", "xgboost", "lightgbm", "prometheus", "grafana", "k6", "langfuse", "chromadb", "pgvector",
    "github actions", "pytest", "redis geo", "litert", "tensorrt", "openvino", "yolov8", "gemma", "groq",
})
# A letter term is supported if any of these appears in the CV.
ALIASES = {
    "golang": [r"\bgo\b"], "postgres": ["postgresql"], "postgresql": ["postgres"], "ci/cd": ["github actions", "ci"],
    "rest api": ["rest apis", "rest"], "llm": ["llms"], "gcp": ["google cloud"], "yolov8": ["yolov8s"],
    "machine learning": ["ml"], "computer vision": ["yolo", "opencv"],
}


def _has(term: str, text: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9+#])", text) is not None


def _supported(term: str, cv_low: str) -> bool:
    if _has(term, cv_low):
        return True
    return any(re.search(a, cv_low) if a.startswith("\\b") else _has(a, cv_low) for a in ALIASES.get(term, []))


# ------------------------------------------------------------------ CV store
def cv_path():
    return config.DATA_DIR / "cv.txt"  # read at call time so tests can redirect it


def save_cv(data: bytes, filename: str) -> str:
    """Keep the CV text locally (data/ is gitignored) for cover letters."""
    text = read_cv(data, filename)
    cv_path().parent.mkdir(parents=True, exist_ok=True)
    cv_path().write_text(text, encoding="utf-8")
    return text


def load_cv() -> str | None:
    return cv_path().read_text(encoding="utf-8") if cv_path().exists() else None


# ---------------------------------------------------------------- evidence
@dataclass
class Evidence:
    id: str
    source: str        # project / role / section name
    kind: str          # project | summary | award | other
    text: str
    context: str = ""  # full header line (tech stack), used for retrieval only


_SECTION = {"summary": "summary", "profile": "summary", "projects": "project", "project": "project",
            "experience": "project", "research experience": "project", "work experience": "project",
            "awards & leadership": "award", "awards": "award", "achievements": "award", "leadership": "award"}


def parse_cv(cv: str) -> list[Evidence]:
    """Split a CV into citable evidence. Headers are ALL-CAPS lines; inside projects and
    experience, a line ending in a year (or year range) starts a new item."""
    items, section, source, context = [], "other", "", ""
    for raw in cv.splitlines():
        line = raw.strip(" \t•-–")
        if not line:
            continue
        if line.isupper() and len(line) < 40:
            section, source = _SECTION.get(line.lower(), "other"), ""
            continue
        if "github.com/" in line and len(line) < 80:
            continue
        if section == "project" and re.search(r"\b20\d\d\b(\s*[–-]\s*(20\d\d|present|now))?\s*$", line, re.I) \
                and len(line) < 160:
            source, context = re.split(r"\s{2,}|\t| — | – ", line)[0].strip(), line
            continue
        if section == "project" and len(line) >= 40:
            items.append(Evidence("", source or "a project", "project", line, context))
        elif section == "summary":
            items += [Evidence("", "summary", "summary", s.strip()) for s in re.split(r"(?<=\.)\s+", line) if s.strip()]
        elif section == "award":
            items.append(Evidence("", "awards", "award", line))
    for i, ev in enumerate(items, 1):
        ev.id = f"B{i}"
    return items


# Tools imply the field they belong to, so a YOLO bullet matches a "computer vision" job.
EXPANSIONS = {
    "yolo": "computer vision object detection deep learning model", "yolov8": "computer vision object detection deep learning",
    "yolov8s": "computer vision object detection deep learning", "opencv": "computer vision",
    "litert": "on-device quantization deploy inference model", "gemma": "llm on-device model inference",
    "langgraph": "llm agent", "langchain": "llm agent", "rag": "llm retrieval", "chromadb": "vector retrieval",
    "prometheus": "monitoring observability", "grafana": "monitoring observability", "k6": "load test performance",
    "xgboost": "machine learning model", "scikit-learn": "machine learning model", "pytest": "unit test testing",
    "redis": "backend cache", "fastapi": "backend api", "postgresql": "database sql",
}


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


def _bag(text: str) -> set[str]:
    toks = _tokens(text)
    toks += [x for t in toks for x in _tokens(EXPANSIONS.get(t, ""))]
    return {_stem(t) for t in toks}


def retrieve(evidence: list[Evidence], job_text: str, k: int = 3, per_source: int = 2) -> list[Evidence]:
    """Project evidence most similar to the job (stemmed token overlap weighted by rarity)."""
    projects = [e for e in evidence if e.kind == "project"]
    job = _bag(job_text)
    bags = {e.id: _bag(f"{e.text} {e.context or e.source}") for e in projects}
    df: dict[str, int] = {}
    for b in bags.values():
        for t in b:
            df[t] = df.get(t, 0) + 1

    def score(e: Evidence) -> float:
        return sum(1 / df[t] for t in bags[e.id] & job)

    out, used = [], {}
    for e in sorted(projects, key=lambda x: (-score(x), x.id)):
        if used.get(e.source, 0) < per_source and score(e) > 0:
            out.append(e)
            used[e.source] = used.get(e.source, 0) + 1
        if len(out) == k:
            break
    return out


# ----------------------------------------------------------------- writers
def _cased(term: str, cv: str) -> str:
    """The term as the CV spells it ("PyTorch", not "pytorch")."""
    m = re.search(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", cv, re.I)
    return m.group(0) if m else term


def _lower_first(s: str) -> str:
    return s[0].lower() + s[1:] if len(s) > 1 and s[1].islower() else s


def template_letter(job, evidence: list[Evidence], picked: list[Evidence], cv: str) -> str:
    """Deterministic draft: every factual sentence is copied from the CV."""
    summary = next((e.text for e in evidence if e.kind == "summary"), "")
    if summary and not re.match(r"(I|My|As)\b", summary):  # CV summaries usually drop the subject
        summary = f"I am {'an' if summary[0].lower() in 'aeiou' else 'a'} {summary}"
    availability = next((s.strip() for s in re.split(r"(?<=\.)\s+", cv) if re.search(r"\bavailable\b", s, re.I)), "")
    if availability and availability in summary:
        availability = ""
    if availability and not re.match(r"(I|My)\b", availability):
        availability = "I am " + _lower_first(availability)
    groups: dict[str, list[str]] = {}
    for e in picked:  # one sentence per project, even when two of its bullets were picked
        groups.setdefault(e.source, []).append(_lower_first(e.text.rstrip(".")))
    body = " ".join(f"In {src}, I {'; I also '.join(bul)}." for src, bul in groups.items())
    cv_low, job_low = cv.lower(), f"{job['title']} {job['description'] or ''}".lower()
    overlap = [_cased(s, cv) for s in TECH_VOCAB if _has(s, job_low) and _supported(s, cv_low)][:5]
    tools = (f"The role's focus on {', '.join(overlap[:-1])} and {overlap[-1]}" if len(overlap) > 1 else
             f"The role's focus on {overlap[0]}" if overlap else "")
    first = cv.strip().splitlines()[0].strip().title() if cv.strip() else ""
    name = first if first and len(first) < 40 and not re.search(r"\d|@", first) else ""
    parts = [f"Dear {job['company']} Hiring Team,",
             f"I would like to apply for the {job['title']} position at {job['company']}. {summary}".strip(),
             body,
             (tools + " matches the tools I have used in these projects. " if tools else "") + availability,
             f"Thank you for considering my application. I would welcome the chance to discuss how I can "
             f"contribute to {job['company']}.",
             f"Kind regards,\n{name}".strip()]
    return "\n\n".join(p.strip() for p in parts if p.strip())


class _Draft(BaseModel):
    letter: str


PROMPT = """Write a cover letter for the job below, in {lang}, at most 220 words.
Use ONLY the evidence items. After every sentence that states something about the candidate,
cite the evidence it comes from, like [B3]. Do not mention any technology, number, employer
or achievement that is not in the evidence. Name the company and the role. No placeholders.
{repair}
JOB: {title} at {company}
{job_text}

EVIDENCE:
{evidence}"""


def llm_letter(job, evidence: list[Evidence], picked: list[Evidence], lang: str, repair: str = "") -> str:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    chosen = picked + [e for e in evidence if e.kind in ("summary", "award")][:4]
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        contents=PROMPT.format(lang="Indonesian" if lang == "id" else "English", repair=repair,
                               title=job["title"], company=job["company"],
                               job_text=(job["description"] or "")[:3000],
                               evidence="\n".join(f"[{e.id}] ({e.source}) {e.text}" for e in chosen)),
        config={"response_mime_type": "application/json", "response_schema": _Draft},
    )
    return (resp.parsed if isinstance(resp.parsed, _Draft) else _Draft.model_validate_json(resp.text)).letter


# ----------------------------------------------------------------- checker
_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")
_CITE = re.compile(r"\s*\[(B\d+)\]")


def _num_supported(n: str, *texts: str) -> bool:
    variants = {n, n.replace(",", "."), n.replace(".", ","), n.replace(",", "")}
    return any(re.search(r"(?<![\d.,])" + re.escape(v) + r"(?![\d])", t) for v in variants for t in texts)


def check(letter: str, cv: str, job, other_companies: list[str], evidence_ids: set[str] | None = None) -> dict:
    issues = []
    cites = set(_CITE.findall(letter))
    if evidence_ids is not None:
        issues += [{"type": "bad_citation", "detail": c} for c in sorted(cites - evidence_ids)]
    text = _CITE.sub("", letter)
    low, cv_low = text.lower(), cv.lower()
    job_text = f"{job['title']}\n{job['description'] or ''}"
    # The role's title and company are quoted, not claimed ("Payment Rails" is not a Rails skill).
    claims = low.replace(job["title"].lower(), " ").replace(job["company"].lower(), " ")
    for term in TECH_VOCAB:
        if _has(term, claims) and not _supported(term, cv_low):
            issues.append({"type": "unsupported_skill", "detail": term})
    for n in sorted(set(_NUM.findall(text))):
        if not _num_supported(n, cv, job_text):
            issues.append({"type": "unsupported_number", "detail": n})
    target = job["company"].lower()
    for name in other_companies:
        nl = name.lower()
        if len(name) < 4 or nl in target or target in nl or nl in cv_low:
            continue
        if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text):  # case-sensitive: "grab" the verb is fine
            issues.append({"type": "wrong_company", "detail": name})
    if target not in low:
        issues.append({"type": "missing_company", "detail": job["company"]})
    return {"passed": not issues, "issues": issues}


def other_companies(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT DISTINCT company FROM jobs WHERE company != ''")]


# -------------------------------------------------------------------- API
def generate(conn: sqlite3.Connection, job_id: str, lang: str = "en", use_llm: bool | None = None,
             cv: str | None = None, save: bool = True) -> dict:
    cv = cv or load_cv()
    if not cv:
        raise FileNotFoundError("Belum ada CV tersimpan. Simpan dulu: `offerpath cv set <file>` atau halaman Profil & CV.")
    job = db.get_job(conn, job_id)
    if not job:
        raise KeyError(job_id)
    evidence = parse_cv(cv)
    picked = retrieve(evidence, f"{job['title']} {job['title']} {job['description'] or ''}")
    others = other_companies(conn)
    ids = {e.id for e in evidence}
    if use_llm is None:
        use_llm = bool(os.getenv("GEMINI_API_KEY"))
    method, notes = "template", []
    if use_llm:
        try:
            raw = llm_letter(job, evidence, picked, lang)
            report = check(raw, cv, job, others, ids)
            method = "gemini"
            if not report["passed"]:  # one repair round with the issues fed back
                fix = "Your previous draft had these problems, fix all of them: " + "; ".join(
                    f"{i['type']}: {i['detail']}" for i in report["issues"])
                raw = llm_letter(job, evidence, picked, lang, repair=fix)
                method = "gemini+repair"
            letter = raw
        except Exception as e:  # quota / network → deterministic fallback
            notes.append(f"LLM gagal ({type(e).__name__}), pakai template.")
            use_llm = False
    if not use_llm:
        if lang == "id":
            notes.append("Template hanya tersedia dalam English; isi GEMINI_API_KEY untuk Bahasa Indonesia.")
        letter = template_letter(job, evidence, picked, cv)
    report = check(letter, cv, job, others, ids)
    clean = _CITE.sub("", letter)
    result = {"job_id": job_id, "method": method, "letter": clean, "report": report, "notes": notes,
              "evidence": [e.__dict__ for e in picked]}
    if save:
        conn.execute("INSERT INTO cover_letters (job_id, method, letter, report, created_at) VALUES (?,?,?,?,?)",
                     (job_id, method, clean, json.dumps(report), db._now()))
        conn.commit()
    return result


# ------------------------------------------------------- guardrail evaluation
MUTATIONS = ["unsupported_skill", "unsupported_number", "wrong_company", "missing_company"]


def _mutate(kind: str, letter: str, job, cv: str, others: list[str], rng: random.Random) -> str:
    cv_low = cv.lower()
    if kind == "unsupported_skill":
        skill = rng.choice([s for s in TECH_VOCAB if not _supported(s, cv_low) and len(s) > 3])
        return letter.replace("\n\nThank you", f"\n\nI also have production experience with {skill}.\n\nThank you", 1)
    if kind == "unsupported_number":
        nums = [n for n in _NUM.findall(letter) if not re.fullmatch(r"20\d\d", n)]
        if nums:  # change a standalone figure the letter already states (never digits inside an id)
            n = rng.choice(nums)
            fake = str(round(float(n.replace(",", "")) * 1.7 + 3, 1)).removesuffix(".0")
            return re.sub(r"(?<![\w.])" + re.escape(n) + r"(?![\d])", fake, letter, count=1)
        return letter.replace("\n\nThank you", "\n\nThis work cut costs by 37%.\n\nThank you", 1)
    if kind == "wrong_company":
        other = rng.choice([o for o in others if len(o) >= 4 and o.lower() not in job["company"].lower()
                            and o.lower() not in cv_low])
        return letter.replace(f"contribute to {job['company']}", f"contribute to {other}", 1)
    if kind == "missing_company":
        return re.sub(re.escape(job["company"]), "your company", letter, flags=re.I)
    raise ValueError(kind)


def guardrail_eval(conn: sqlite3.Connection, cv: str | None = None, n_jobs: int = 40, seed: int = 0) -> dict:
    """Mutation test of `check()` over template letters for the top local jobs."""
    cv = cv or load_cv()
    if not cv:
        raise FileNotFoundError("Belum ada CV tersimpan.")
    rng = random.Random(seed)
    others = other_companies(conn)
    rows = [r for r in conn.execute("SELECT * FROM jobs WHERE hidden = 0 AND score IS NOT NULL ORDER BY score DESC")
            if not {"abroad", "foreign_remote"} & set(json.loads(r["breakdown"] or "{}").get("flags", []))][:n_jobs]
    evidence = parse_cv(cv)
    clean_fp, caught = 0, {k: 0 for k in MUTATIONS}
    examples = {}
    for job in rows:
        letter = template_letter(job, evidence, retrieve(evidence, f"{job['title']} {job['description'] or ''}"), cv)
        if not check(letter, cv, job, others)["passed"]:
            clean_fp += 1
        for kind in MUTATIONS:
            bad = _mutate(kind, letter, job, cv, others, rng)
            found = {i["type"] for i in check(bad, cv, job, others)["issues"]}
            caught[kind] += kind in found
            examples.setdefault(kind, next((i for i in check(bad, cv, job, others)["issues"] if i["type"] == kind),
                                           None))
    n = len(rows)
    return {"n_letters": n, "false_positive_rate": clean_fp / n if n else None,
            "recall": {k: v / n if n else None for k, v in caught.items()}, "examples": examples}
