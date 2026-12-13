"""Turn job posts from social media (Instagram, X, LinkedIn posts, Telegram,
WhatsApp groups, text copied from posters) into structured jobs.

Instagram/X/WhatsApp have no public job API and scraping them needs a login,
so the flow is copy-paste: an LLM (Gemini, JSON-schema output) extracts title,
company, location, pay, deadline and requirements. Without an API key a regex
heuristic is used instead.
"""
from __future__ import annotations

import os
import re

from pydantic import BaseModel, Field

from ..models import Job


class ExtractedJob(BaseModel):
    title: str = Field(description="Position title, e.g. 'AI Engineer Intern'")
    company: str = Field(description="Company name; '(unknown)' if not stated")
    location: str = Field(default="", description="City/area, or 'Remote'")
    salary_text: str = Field(default="", description="Pay / allowance (uang saku) exactly as written; empty if not stated")
    is_paid: bool | None = Field(default=None, description="True if clearly paid, False if clearly unpaid, null if not stated")
    deadline: str = Field(default="", description="Application deadline, YYYY-MM-DD when possible")
    apply_link: str = Field(default="", description="URL or e-mail to apply")
    requirements: list[str] = Field(default_factory=list, description="Requested qualifications / skills")
    summary: str = Field(default="", description="1–2 sentence summary of the role, in the post's language")


PROMPT = """Extract the job opening from this social-media post (Indonesian or English).
If the post lists several positions, pick the one MOST related to AI / ML / data.
Never invent values: leave a field empty when the post doesn't state it.

POST:
\"\"\"{text}\"\"\""""


def extract_with_llm(text: str) -> ExtractedJob:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        contents=PROMPT.format(text=text[:8000]),
        config={"response_mime_type": "application/json", "response_schema": ExtractedJob},
    )
    return resp.parsed if isinstance(resp.parsed, ExtractedJob) else ExtractedJob.model_validate_json(resp.text)


_CITIES = r"(Jakarta(?: \w+)?|Bekasi|Cikarang|Karawang|Bandung|Depok|Bogor|Tangerang|BSD|Surabaya|Yogyakarta|Remote|WFH|Hybrid)"


def extract_heuristic(text: str) -> ExtractedJob:
    lines = [l.strip(" *#•-–|") for l in text.splitlines() if l.strip()]
    title = next((l for l in lines if re.search(r"intern|magang|engineer|scien|analyst", l, re.I)), lines[0] if lines else "")
    company = ""
    # "… di PT Glair AI" → split the company off the title. [ \t] keeps it on one line.
    m = re.search(r"(?:\b(?:at|di)[ \t]+|@[ \t]?)?((?:PT\.?[ \t]+)?[A-Z][\w.&]*(?:[ \t]+[A-Z][\w.&]*){0,3})[ \t]*$",
                  title)
    if m and m.group(0) != title and re.match(r"\s*(?:at|di|@)", m.group(0), re.I):
        company = m.group(1).strip()
        title = title[: m.start()].strip()
    else:
        m = re.search(r"\bPT\.?[ \t]+[A-Z][\w.&]*(?:[ \t]+[A-Z][\w.&]*){0,3}", text)
        company = m.group(0).strip() if m else ""
    title = re.sub(r"^\W+", "", title)
    title = re.sub(r"^(?:open recruitment|we'?re hiring|hiring|lowongan|loker|dibuka)\W*", "", title, flags=re.I).strip()
    loc = re.search(_CITIES, text, re.I)
    sal = re.search(r"(?:Rp\.?|IDR)\s?[\d.,]+(?:\s?(?:jt|juta|rb|ribu|k))?(?:\s?[-–]\s?(?:Rp\.?)?\s?[\d.,]+(?:\s?(?:jt|juta))?)?|uang saku[^\n]*|paid[^\n]*", text, re.I)
    link = re.search(r"https?://\S+|[\w.+-]+@[\w-]+\.[\w.]+", text)
    return ExtractedJob(
        title=title[:120], company=company or "(unknown)",
        location=loc.group(0) if loc else "", salary_text=sal.group(0)[:80] if sal else "",
        apply_link=link.group(0) if link else "", summary="",
    )


def parse_post(text: str, source: str = "instagram", url: str = "", use_llm: bool | None = None) -> tuple[Job, ExtractedJob, str]:
    """Return (job, extracted fields, extraction method used)."""
    if use_llm is None:
        use_llm = bool(os.getenv("GEMINI_API_KEY"))
    method = "heuristic"
    ex = None
    if use_llm:
        try:
            ex, method = extract_with_llm(text), "gemini"
        except Exception as e:  # quota exhausted / offline → fall back
            method = f"heuristic (LLM gagal: {type(e).__name__})"
    if ex is None:
        ex = extract_heuristic(text)

    salary = ex.salary_text or ("paid" if ex.is_paid else "unpaid" if ex.is_paid is False else "")
    extra = []
    if ex.deadline:
        extra.append(f"Deadline: {ex.deadline}")
    if ex.requirements:
        extra.append("Requirements: " + "; ".join(ex.requirements))
    if ex.summary:
        extra.append(ex.summary)
    job = Job(
        title=ex.title, company=ex.company, location=ex.location,
        description="\n".join(extra) + "\n\n---\n" + text,
        url=url or ex.apply_link, source=source, salary_text=salary,
        is_remote=bool(re.search(r"remote|wfh", ex.location, re.I)),
    )
    return job, ex, method
