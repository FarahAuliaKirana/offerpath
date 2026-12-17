"""Company career pages through the official public ATS APIs.

Most AI labs and Silicon Valley startups host their job boards on Greenhouse,
Lever or Ashby; several Indonesian tech companies (Grab, Alodokter, Stockbit)
use SmartRecruiters. All four expose a documented, unauthenticated JSON API.
This is the cleanest source in the project: stable, no scraping, full text.
"""
from __future__ import annotations

import re
from collections.abc import Iterator

from ..models import Job
from .base import clean, get_json, strip_html


def greenhouse(board: str, company: str) -> Iterator[Job]:
    data = get_json(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true")
    for j in data.get("jobs", []):
        yield Job(
            title=clean(j.get("title")), company=company,
            location=clean((j.get("location") or {}).get("name")),
            description=strip_html(j.get("content")), url=clean(j.get("absolute_url")),
            source="greenhouse", date_posted=clean(j.get("updated_at"))[:10] or None,
        )


def lever(board: str, company: str) -> Iterator[Job]:
    for j in get_json(f"https://api.lever.co/v0/postings/{board}?mode=json"):
        cats = j.get("categories") or {}
        yield Job(
            title=clean(j.get("text")), company=company,
            location=", ".join(filter(None, [clean(cats.get("location")), clean(j.get("workplaceType"))])),
            description=f"Commitment: {clean(cats.get('commitment'))}\n\n{clean(j.get('descriptionPlain'))}\n\n"
                        f"{clean(j.get('additionalPlain'))}",
            url=clean(j.get("hostedUrl")), source="lever",
            is_remote=clean(j.get("workplaceType")).lower() == "remote",
        )


def ashby(board: str, company: str) -> Iterator[Job]:
    data = get_json(f"https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true")
    for j in data.get("jobs", []):
        comp = (j.get("compensation") or {}).get("compensationTierSummary") or ""
        yield Job(
            title=clean(j.get("title")), company=company,
            location=clean(j.get("location")) + (" (remote)" if j.get("isRemote") else ""),
            description=f"Employment: {clean(j.get('employmentType'))}\n\n{clean(j.get('descriptionPlain'))}",
            url=clean(j.get("jobUrl")), source="ashby", salary_text=clean(comp),
            date_posted=clean(j.get("publishedAt"))[:10] or None, is_remote=bool(j.get("isRemote")),
        )


def smartrecruiters(board: str, company: str, keep: re.Pattern | None = None, country: str = "") -> Iterator[Job]:
    """The list endpoint has no description, so details are fetched only for postings
    that pass the title filter (and the country filter: Grab alone has 400+ roles)."""
    base = f"https://api.smartrecruiters.com/v1/companies/{board}/postings"
    offset, total = 0, 1
    while offset < total:
        page = get_json(f"{base}?limit=100&offset={offset}")
        total, offset = page.get("totalFound", 0), offset + 100
        for j in page.get("content", []):
            loc = j.get("location") or {}
            if country and loc.get("country") != country:
                continue
            if keep and not keep.search(clean(j.get("name"))):
                continue
            ad = (get_json(f"{base}/{j['id']}").get("jobAd") or {}).get("sections") or {}
            text = "\n\n".join(strip_html((ad.get(k) or {}).get("text")) for k in
                                ("jobDescription", "qualifications", "additionalInformation"))
            level = ((j.get("experienceLevel") or {}).get("id") or "").replace("_", " ")
            city = ", ".join(filter(None, [clean(loc.get("city")), "Indonesia" if loc.get("country") == "id"
                                           else clean(loc.get("country")).upper()]))
            yield Job(
                title=clean(j.get("name")), company=company, location=city + (" (remote)" if loc.get("remote") else ""),
                description=f"Experience level: {level}\n\n{text}", source="smartrecruiters",
                url=f"https://jobs.smartrecruiters.com/{board}/{j['id']}",
                date_posted=clean(j.get("releasedDate"))[:10] or None, is_remote=bool(loc.get("remote")),
            )


PROVIDERS = {"greenhouse": greenhouse, "lever": lever, "ashby": ashby, "smartrecruiters": smartrecruiters}


def fetch_boards(boards: dict[str, dict], keep_title: str) -> Iterator[Job]:
    """Yield only postings whose title matches `keep_title` (regex) — big boards
    have hundreds of roles and we only care about relevant ones. A board is
    `token: "Display name"` or `token: {name: ..., country: id}` (SmartRecruiters)."""
    rx = re.compile(keep_title, re.I)
    for provider, companies in boards.items():
        for board, spec in (companies or {}).items():
            name, country = (spec, "") if isinstance(spec, str) else (spec["name"], spec.get("country", ""))
            if provider == "smartrecruiters":
                yield from smartrecruiters(board, name, rx, country)
                continue
            for job in PROVIDERS[provider](board, name):
                if rx.search(job.title):
                    yield job
