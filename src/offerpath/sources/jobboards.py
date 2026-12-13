"""LinkedIn, Indeed, Google Jobs and Glassdoor via JobSpy.

JobSpy reads public search pages (no login), so no personal account is ever at
risk. Keep volume low (1–2 runs/day): LinkedIn rate-limits aggressively (HTTP 429).
"""
from __future__ import annotations

from collections.abc import Iterator

from ..models import Job
from .base import clean, log, salary_text


def row_to_job(row: dict) -> Job:
    return Job(
        title=clean(row.get("title")),
        company=clean(row.get("company")) or "(unknown)",
        location=clean(row.get("location")),
        description=clean(row.get("description")),
        url=clean(row.get("job_url_direct")) or clean(row.get("job_url")),
        source=clean(row.get("site")) or "jobboard",
        date_posted=clean(row.get("date_posted")) or None,
        salary_text=salary_text(row.get("min_amount"), row.get("max_amount"), row.get("currency"), row.get("interval")),
        is_remote=str(row.get("is_remote")).lower() in ("true", "1"),  # NaN-safe
    )


def fetch(term: str, location: str, limit: int, sites: list[str], hours_old: int | None = 336) -> Iterator[Job]:
    from jobspy import scrape_jobs  # lazy: pulls in pandas/pyarrow

    df = scrape_jobs(
        site_name=sites,
        search_term=term,
        google_search_term=f"{term} near {location} since last 2 weeks",
        location=location,
        results_wanted=limit,
        hours_old=hours_old,
        country_indeed="indonesia",
        linkedin_fetch_description=True,
        description_format="markdown",
        verbose=0,
    )
    for row in df.to_dict(orient="records"):
        job = row_to_job(row)
        if job.title:
            yield job
    log.info("jobspy %s @ %s → %d rows", term, location, len(df))
