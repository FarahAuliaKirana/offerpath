"""Core data model."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone


def _norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


@dataclass
class Job:
    title: str
    company: str
    location: str = ""
    description: str = ""
    url: str = ""
    source: str = "manual"          # linkedin / indeed / google / instagram / manual / ...
    date_posted: str | None = None
    salary_text: str = ""
    is_remote: bool = False
    fetched_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def fingerprint(self) -> str:
        """Stable ID for cross-source dedupe: the same opening on LinkedIn and
        Google Jobs (same company + title + city) becomes one record."""
        key = f"{_norm(self.company)}|{_norm(self.title)}|{_norm(self.location).split(' ')[0] if self.location else ''}"
        return hashlib.sha1(key.encode()).hexdigest()[:16]


# Application pipeline, in hiring-process order. Labels are shown in the (Indonesian) UI.
STATUSES: list[tuple[str, str]] = [
    ("disimpan", "Disimpan"),
    ("mau_daftar", "Mau daftar"),
    ("sudah_daftar", "Sudah daftar"),
    ("tes_online", "Tes / take-home"),
    ("interview_hr", "Interview HR"),
    ("interview_user", "Interview teknikal"),
    ("offer", "Offer"),
    ("diterima", "Diterima"),
    ("ditolak", "Ditolak"),
    ("ghosting", "Ghosting"),
    ("mundur", "Mundur"),
]
STATUS_LABEL = dict(STATUSES)
ACTIVE_STATUSES = {"sudah_daftar", "tes_online", "interview_hr", "interview_user", "offer"}
CLOSED_STATUSES = {"diterima", "ditolak", "ghosting", "mundur"}
# Stages that count as "the company responded" for the response rate.
RESPONDED_STATUSES = {"tes_online", "interview_hr", "interview_user", "offer", "diterima", "ditolak"}
