"""Indonesian job platforms: Kalibrr, Glints, Dealls.

Each uses the same public JSON the platform's own website loads — no login,
no API key. Endpoints are undocumented, so every parser is defensive and a
broken source is skipped instead of failing the whole run.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from urllib.parse import quote_plus

from ..models import Job
from .base import clean, get_json, salary_text, session, strip_html


# ------------------------------------------------------------------ Kalibrr
def kalibrr(term: str, location: str, limit: int) -> Iterator[Job]:
    data = get_json(f"https://www.kalibrr.com/kjs/job_board/search?limit={limit}&offset=0&text={quote_plus(term)}")
    for j in data.get("jobs", []):
        addr = ((j.get("google_location") or {}).get("address_components") or {})
        company = j.get("company") or {}
        quals = strip_html(j.get("qualifications"))
        yield Job(
            title=clean(j.get("name")),
            company=clean(company.get("name") or j.get("company_name")) or "(unknown)",
            location=", ".join(filter(None, [clean(addr.get("city")), clean(addr.get("region"))])),
            description=f"Employment: {clean(j.get('tenure'))}\n\n{strip_html(j.get('description'))}\n\n{quals}",
            url=f"https://www.kalibrr.com/c/{company.get('code', '')}/jobs/{j.get('id')}/{j.get('slug', '')}",
            source="kalibrr",
            date_posted=clean(j.get("activation_date"))[:10] or None,
            salary_text=salary_text(j.get("base_salary"), j.get("maximum_salary"), j.get("salary_currency"),
                                    j.get("salary_interval")),
            is_remote=bool(j.get("is_work_from_home")),
        )


# ------------------------------------------------------------------- Glints
_NEXT_DATA = re.compile(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _glints_location(job: dict) -> str:
    loc = job.get("location") or {}
    names = [loc.get("formattedName")]
    for p in loc.get("parents") or []:
        names.append(p.get("formattedName"))
    if not any(names) and job.get("city"):
        names = [job["city"].get("name")]
    return ", ".join(dict.fromkeys(filter(None, names)))  # dedupe, keep order


def glints(term: str, location: str, limit: int) -> Iterator[Job]:
    # Glints' GraphQL API ignores the search term from outside the site, but the
    # server-rendered explore page embeds the exact same results in __NEXT_DATA__.
    url = f"https://glints.com/id/opportunities/jobs/explore?keyword={quote_plus(term)}&country=ID"
    r = session().get(url)
    r.raise_for_status()
    m = _NEXT_DATA.search(r.text)
    if not m:
        raise RuntimeError("Glints page layout changed (no __NEXT_DATA__)")
    jobs = json.loads(m.group(1))["props"]["pageProps"]["initialJobs"]["jobsInPage"]
    for j in jobs[:limit]:
        sal = (j.get("salaries") or [{}])[0] if j.get("shouldShowSalary") else {}
        skills = [s.get("skill", {}).get("name") for s in j.get("skills") or [] if isinstance(s, dict)]
        title = clean(j.get("title"))
        yield Job(
            title=title,
            company=clean((j.get("company") or {}).get("name")) or "(unknown)",
            location=_glints_location(j),
            description=f"Employment: {clean(j.get('type'))} · {clean(j.get('workArrangementOption'))}\n"
                        f"Skills: {', '.join(filter(None, skills))}",
            url=f"https://glints.com/id/opportunities/jobs/{_slug(title)}/{j.get('id')}",
            source="glints",
            date_posted=clean(j.get("createdAt"))[:10] or None,
            salary_text=salary_text(sal.get("minAmount"), sal.get("maxAmount"), sal.get("CurrencyCode"), "month"),
            is_remote=clean(j.get("workArrangementOption")).upper() == "REMOTE",
        )


# ------------------------------------------------------------------- Dealls
def dealls(term: str, location: str, limit: int) -> Iterator[Job]:
    # Dealls' search matches role names strictly: "data scientist intern" finds
    # nothing, so drop the internship words and let the scorer judge seniority.
    term = re.sub(r"\b(intern(ship)?|magang)\b", "", term, flags=re.I).strip()
    data = get_json(f"https://api.sejutacita.id/v1/explore-job/job?page=1&limit={limit}&search={quote_plus(term)}")
    for j in (data.get("data") or {}).get("docs", []):
        company = j.get("company") or {}
        rng = j.get("salaryRange") or {}
        skills = [s.get("name") for s in j.get("skills") or [] if isinstance(s, dict)]
        sal = salary_text(rng.get("start"), rng.get("end"), "IDR", "month")
        yield Job(
            title=clean(j.get("role")),
            company=clean(company.get("name")) or "(unknown)",
            location=", ".join(filter(None, [clean((j.get("city") or {}).get("name")),
                                             clean((j.get("country") or {}).get("name"))])),
            description=f"Employment: {', '.join(j.get('employmentTypes') or [])} · {clean(j.get('workplaceType'))}\n"
                        f"Sector: {clean(company.get('sector'))}\nSkills: {', '.join(filter(None, skills))}",
            url=f"https://dealls.com/loker/{j.get('slug')}~{company.get('slug', '')}",
            source="dealls",
            date_posted=clean(j.get("publishedAt"))[:10] or None,
            salary_text=sal or ("paid" if j.get("salaryType") == "paid" else "unpaid" if j.get("salaryType") == "unpaid" else ""),
            is_remote=clean(j.get("workplaceType")).lower() == "remote",
        )
