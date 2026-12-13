"""Shared helpers for job sources."""
from __future__ import annotations

import html
import logging
import math
import re
import time
from functools import lru_cache

log = logging.getLogger("offerpath.sources")

USER_AGENT_IMPERSONATE = "chrome"  # curl_cffi TLS fingerprint; plain requests get blocked by Cloudflare


@lru_cache(maxsize=1)
def session():
    from curl_cffi import requests

    return requests.Session(impersonate=USER_AGENT_IMPERSONATE, timeout=30)


def get_json(url: str, *, retries: int = 2, **kw):
    """GET with small exponential backoff. Raises on final failure."""
    for attempt in range(retries + 1):
        r = session().get(url, **kw)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503) and attempt < retries:
            time.sleep(2 ** (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"unreachable: {url}")


def clean(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v).strip()


_TAG = re.compile(r"<[^>]+>")


def strip_html(text: str | None) -> str:
    """Rough HTML → text, good enough for keyword scoring."""
    if not text:
        return ""
    if "&lt;" in text:  # Greenhouse sends entity-escaped HTML: unescape once before stripping tags
        text = html.unescape(text)
    text = re.sub(r"</(p|li|h\d|div)>|<br\s*/?>", "\n", text, flags=re.I)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(_TAG.sub("", text))).strip()


def salary_text(lo, hi, currency="", interval="") -> str:
    lo, hi = clean(lo), clean(hi)
    if not (lo or hi):
        return ""
    rng = f"{lo}–{hi}" if lo and hi and lo != hi else (lo or hi)
    return f"{clean(currency)} {rng}{' / ' + clean(interval) if clean(interval) else ''}".strip()
