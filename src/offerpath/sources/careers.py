"""Company career pages through the official public ATS APIs.

Most AI labs and Silicon Valley startups host their job boards on Greenhouse,
Lever or Ashby, and all three expose a documented, unauthenticated JSON API.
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


PROVIDERS = {"greenhouse": greenhouse, "lever": lever, "ashby": ashby}


def fetch_boards(boards: dict[str, dict[str, str]], keep_title: str) -> Iterator[Job]:
    """Yield only postings whose title matches `keep_title` (regex) — big boards
    have hundreds of roles and we only care about AI/ML/data and internships."""
    rx = re.compile(keep_title, re.I)
    for provider, companies in boards.items():
        for board, company in companies.items():
            for job in PROVIDERS[provider](board, company):
                if rx.search(job.title):
                    yield job
