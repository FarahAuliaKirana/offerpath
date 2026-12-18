"""Fuzzy dedupe: the same opening listed with slightly different titles or city spellings.

The fingerprint in models.py only merges exact matches (company | title | first word of the
location). Job boards disagree on the details, so one opening can show up as
"Data Scientist Intern - KYC" and "GoTo Financial - Data Scientist Intern - KYC", or in
"Jakarta" and "South Jakarta". This module decides when two records are the same opening.

The rule is deliberately conservative: a false merge hides a real opening, which is worse
than showing one twice. Titles must match after normalisation, so a different seniority
("Senior" vs "Lead") or team ("Lending" vs "Payments") keeps two records apart.
"""
from __future__ import annotations

import csv
import io
import random
import re
from dataclasses import dataclass

# --------------------------------------------------------------- normalisation
_COMPANY_NOISE = {"pt", "tbk", "inc", "ltd", "llc", "corp", "corporation", "co", "company",
                  "group", "indonesia", "persero", "the", "limited", "plc", "gmbh", "bv"}

_CITIES = [
    ("jakarta", r"jakarta|\bdki\b"), ("bekasi", r"bekasi"), ("cikarang", r"cikarang"),
    ("karawang", r"karawang"), ("bandung", r"bandung"), ("tangerang", r"tangerang|serpong|bsd"),
    ("depok", r"depok"), ("bogor", r"bogor"), ("surabaya", r"surabaya"),
    ("yogyakarta", r"yogyakarta|jogja|yogya"), ("semarang", r"semarang"), ("medan", r"medan"),
    ("bali", r"\bbali\b|denpasar"), ("makassar", r"makassar"), ("malang", r"malang"),
    ("batam", r"batam"), ("singapore", r"singapore|singapura"),
]
_WORK_MODE = r"remote|hybrid|on-?site|wfo|wfh|work from (?:home|office)"

_SYNONYMS = {"internship": "intern", "interns": "intern", "magang": "intern", "trainee": "intern",
             "sr": "senior", "snr": "senior", "jr": "junior", "engr": "engineer", "engineering": "engineer",
             "developer": "developer", "dev": "developer", "programmer": "developer"}
_FILLER = {"program", "programme", "position", "opportunity", "opening", "vacancy", "role",
           "the", "a", "an", "for", "of", "and", "at", "in", "di", "hiring", "urgent", "urgently",
           "remote", "hybrid", "onsite", "site", "on", "wfo", "wfh", "full", "time", "fulltime",
           "paid", "indonesia", "id", "tbk", "pt"}
# City names that may be dropped from a *title* ("Data Analyst Intern - Jakarta"). Direction
# words and regions are not: "Applied AI Architect - West" is a different req, and "Java" is
# a skill. Those only help to read a *location*.
_CITY_WORDS = {"jakarta", "bekasi", "cikarang", "karawang", "bandung", "tangerang", "serpong", "bsd",
               "depok", "bogor", "surabaya", "yogyakarta", "jogja", "yogya", "semarang", "medan",
               "bali", "denpasar", "makassar", "malang", "batam", "singapore", "singapura"}
_LOC_WORDS = _CITY_WORDS | {"south", "north", "west", "east", "central", "selatan", "utara", "barat",
                            "timur", "pusat", "kota", "kabupaten", "kab", "city", "jawa", "java", "banten",
                            "dki", "metropolitan", "area", "greater"}
_SEP = re.compile(r"\s+[-–—|:]\s+|\s*[|]\s*")


def company_key(company: str) -> str:
    toks = re.findall(r"[a-z0-9]+", (company or "").lower())
    core = [t for t in toks if t not in _COMPANY_NOISE]
    return " ".join(core or toks)


def city_key(location: str) -> str | None:
    """Canonical city, "remote", or None when not stated (None is compatible with anything)."""
    loc = (location or "").lower().strip()
    if not loc:
        return None
    hits = [(m.start(), name) for name, rx in _CITIES for m in [re.search(rx, loc)] if m]
    if hits:
        return min(hits)[1]
    if re.fullmatch(rf"\W*(?:{_WORK_MODE}|anywhere)\W*", loc):
        return "remote"
    first = re.split(r"[,(/]", loc)[0]
    words = [w for w in re.findall(r"[a-z]+", first) if w not in _LOC_WORDS and not re.fullmatch(_WORK_MODE, w)]
    return " ".join(words) or None


# "(Bangkok based, Relocation provided)": the job is in that city, whatever city the job
# board shows it under (LinkedIn lists one such req in Jakarta *and* Bandung).
_BASED = re.compile(r"[(|,-]?\s*([a-z][a-z .]+?)[- ]based\b(?:\s*,?\s*relocation provided)?\s*\)?", re.I)


def work_city(title: str, location: str) -> str | None:
    m = _BASED.search(title or "")
    return city_key(m.group(1)) if m else city_key(location or "")


def title_tokens(title: str, company: str = "") -> frozenset[str]:
    t = _BASED.sub(" ", (title or "").lower()).replace("&", " and ")
    t = re.sub(r"#\s*\d+|\b20\d\d\b", " ", t)                              # "#2", "2026"
    # Drop a leading/trailing segment that is only the company or a business unit of it
    # ("GoTo Financial - Data Scientist Intern"), a city or a work mode.
    comp = set(company_key(company).split())
    parts = [p for p in _SEP.split(t) if p.strip()]
    if len(parts) > 1:
        def noise(seg: str) -> bool:
            w = set(re.findall(r"[a-z0-9]+", seg))
            return bool(w) and (bool(w & comp) and len(w - comp) <= 1 or w <= (_CITY_WORDS | _FILLER))
        while len(parts) > 1 and noise(parts[0]):
            parts.pop(0)
        while len(parts) > 1 and noise(parts[-1]):
            parts.pop()
    t = " ".join(parts)
    t = re.sub(r"\(([^)]*)\)", lambda m: m.group(0) if set(re.findall(r"[a-z]+", m.group(1))) - (_CITY_WORDS | _FILLER) else " ", t)
    toks = [_SYNONYMS.get(w, w) for w in re.findall(r"[a-z0-9]+", t)]
    return frozenset(w for w in toks if w not in _FILLER and w not in _CITY_WORDS and w not in comp)


def _one_typo(a: str, b: str) -> bool:
    if min(len(a), len(b)) < 5 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = sorted((a, b), key=len)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def same_title(a: frozenset[str], b: frozenset[str]) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    da, db_ = a - b, b - a
    return len(da) == len(db_) == 1 and _one_typo(next(iter(da)), next(iter(db_)))


@dataclass(frozen=True)
class Key:
    company: str
    city: str | None
    title: frozenset[str]


def key(row) -> Key:
    return Key(company_key(row["company"]), work_city(row["title"], row["location"]),
               title_tokens(row["title"], row["company"]))


def is_duplicate(a, b) -> bool:
    """True when two job records (rows or Jobs as dicts) are the same opening."""
    ka, kb = (x if isinstance(x, Key) else key(x) for x in (a, b))
    return (ka.company == kb.company
            and (ka.city is None or kb.city is None or ka.city == kb.city)
            and same_title(ka.title, kb.title))


def find_duplicate(conn, job) -> str | None:
    """Id of an existing record that is the same opening as `job`, if any."""
    ck = company_key(job.company)
    if not ck:
        return None
    probe = max(ck.split(), key=len)
    me = Key(ck, work_city(job.title, job.location), title_tokens(job.title, job.company))
    rows = conn.execute("SELECT id, title, company, location FROM jobs WHERE LOWER(company) LIKE ?",
                        (f"%{probe}%",)).fetchall()
    for r in rows:
        if r["id"] != job.fingerprint and is_duplicate(me, r):
            return r["id"]
    return None


# ------------------------------------------------------------ existing records
def duplicate_pairs(conn) -> list[tuple[str, str]]:
    """(keep, drop) pairs among stored jobs. The kept record is the one the user has acted on
    (application or label), else the one seen first."""
    rows = conn.execute("SELECT id, title, company, location, first_seen FROM jobs").fetchall()
    acted = {r[0] for r in conn.execute("SELECT job_id FROM applications")} | \
            {r[0] for r in conn.execute("SELECT job_id FROM labels")}
    by_company: dict[str, list] = {}
    for r in rows:
        by_company.setdefault(company_key(r["company"]), []).append((key(r), r))
    pairs, merged = [], set()
    for group in by_company.values():
        group.sort(key=lambda kr: (kr[1]["id"] not in acted, kr[1]["first_seen"] or "", kr[1]["id"]))
        for i, (ki, ri) in enumerate(group):
            if ri["id"] in merged:
                continue
            for kj, rj in group[i + 1:]:
                if rj["id"] not in merged and is_duplicate(ki, kj):
                    pairs.append((ri["id"], rj["id"]))
                    merged.add(rj["id"])
    return pairs


def merge(conn, keep: str, drop: str) -> bool:
    """Fold `drop` into `keep`. Refuses (returns False) when both carry an application or a
    label for the same profile, because one of them would have to be thrown away."""
    if conn.execute("SELECT 1 FROM applications WHERE job_id=?", (keep,)).fetchone() and \
            conn.execute("SELECT 1 FROM applications WHERE job_id=?", (drop,)).fetchone():
        return False
    if conn.execute("SELECT 1 FROM labels a JOIN labels b ON a.profile = b.profile "
                    "WHERE a.job_id=? AND b.job_id=?", (keep, drop)).fetchone():
        return False
    k = conn.execute("SELECT sources, description, url FROM jobs WHERE id=?", (keep,)).fetchone()
    d = conn.execute("SELECT sources, description, url, first_seen FROM jobs WHERE id=?", (drop,)).fetchone()
    sources = set(filter(None, (k["sources"] or "").split(","))) | set(filter(None, (d["sources"] or "").split(",")))
    desc = d["description"] if len(d["description"] or "") > len(k["description"] or "") else k["description"]
    conn.execute("UPDATE jobs SET sources=?, description=?, url=? WHERE id=?",
                 (",".join(sorted(sources)), desc, k["url"] or d["url"], keep))
    for table in ("applications", "labels", "events", "cover_letters"):
        conn.execute(f"UPDATE {table} SET job_id=? WHERE job_id=?", (keep, drop))
    conn.execute("DELETE FROM embeddings WHERE job_id=?", (drop,))
    conn.execute("DELETE FROM jobs WHERE id=?", (drop,))
    conn.commit()
    return True


# ------------------------------------------------------------------ evaluation
def _jaccard(a: str, b: str) -> float:
    x, y = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(x & y) / len(x | y) if x | y else 0.0


_INDONESIA = re.compile(r"indonesia|jakarta|bekasi|cikarang|karawang|bandung|tangerang|depok|bogor|"
                        r"surabaya|yogya|jogja|semarang|medan|bali|denpasar|makassar|malang|batam|banten|"
                        r"jawa|java|sumatera|sulawesi|kalimantan|\bdki\b", re.I)


def sample_pairs(conn, min_overlap: float = 0.4, low_band: tuple[float, float] = (0.25, 0.4),
                 low_n: int = 24, seed: int = 0) -> list[dict]:
    """Pairs to label, chosen without looking at the matcher being evaluated.

    Population: two jobs at the same company, both in Indonesia (or with no location), which
    is where this tool is used. Every pair whose raw titles overlap by `min_overlap` or more
    (token Jaccard) is included, plus a random sample from a lower band to check that
    duplicates don't hide below that threshold. Pairs alternate between dev (for tuning the
    rules) and test (reported).
    """
    rows = [r for r in conn.execute("SELECT id, title, company, location, sources, url FROM jobs").fetchall()
            if not r["location"] or _INDONESIA.search(r["location"])]
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(company_key(r["company"]), []).append(r)
    high, low = [], []
    for g in groups.values():
        g.sort(key=lambda r: r["id"])
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                s = _jaccard(g[i]["title"], g[j]["title"])
                if s >= min_overlap:
                    high.append((g[i], g[j], s))
                elif low_band[0] <= s < low_band[1]:
                    low.append((g[i], g[j], s))
    rng = random.Random(seed)
    chosen = high + rng.sample(low, min(low_n, len(low)))
    rng.shuffle(chosen)
    return [{"a": a, "b": b, "overlap": round(s, 2), "pair_id": f"P{i + 1:03d}",
             "split": "dev" if i % 2 == 0 else "test"} for i, (a, b, s) in enumerate(chosen)]


CSV_FIELDS = ["pair_id", "split", "same_opening", "company_a", "title_a", "location_a", "sources_a",
              "company_b", "title_b", "location_b", "sources_b", "url_a", "url_b", "id_a", "id_b"]


def export_pairs(pairs: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(CSV_FIELDS)
    for p in pairs:
        a, b = p["a"], p["b"]
        w.writerow([p["pair_id"], p["split"], "", a["company"], a["title"], a["location"], a["sources"],
                    b["company"], b["title"], b["location"], b["sources"], a["url"], b["url"], a["id"], b["id"]])
    return buf.getvalue()


def read_labels(text: str) -> list[dict]:
    delim = ";" if text.split("\n", 1)[0].count(";") >= text.split("\n", 1)[0].count(",") else ","
    out = []
    for r in csv.DictReader(io.StringIO(text), delimiter=delim):
        v = (r.get("same_opening") or "").strip().lower()
        if v in {"1", "y", "ya", "yes", "true"}:
            r["label"] = 1
        elif v in {"0", "n", "no", "tidak", "false"}:
            r["label"] = 0
        else:
            continue
        out.append(r)
    return out


def _pair_rows(r: dict) -> tuple[dict, dict]:
    a = {"title": r["title_a"], "company": r["company_a"], "location": r["location_a"]}
    b = {"title": r["title_b"], "company": r["company_b"], "location": r["location_b"]}
    return a, b


MATCHERS = {
    "fuzzy (this module)": lambda a, b: is_duplicate(a, b),
    "exact fingerprint (before)": lambda a, b: (
        company_key(a["company"]) == company_key(b["company"])
        and a["title"].strip().lower() == b["title"].strip().lower()
        and (a["location"] or " ").split(" ")[0].lower() == (b["location"] or " ").split(" ")[0].lower()),
    "title Jaccard >= 0.6": lambda a, b: _jaccard(a["title"], b["title"]) >= 0.6,
    "title Jaccard >= 0.6 + same city": lambda a, b: (
        _jaccard(a["title"], b["title"]) >= 0.6
        and (city_key(a["location"]) is None or city_key(b["location"]) is None
             or city_key(a["location"]) == city_key(b["location"]))),
}


def evaluate(labels: list[dict], split: str | None = None, sure_only: bool = False) -> dict:
    """Precision / recall per matcher. `sure_only` drops pairs whose label carries a note in
    the optional `unsure` column (borderline cases a careful human could label either way)."""
    rows = [r for r in labels if (split is None or r.get("split") == split)
            and not (sure_only and (r.get("unsure") or "").strip())]
    res = {"n": len(rows), "positives": sum(r["label"] for r in rows), "matchers": {}}
    for name, fn in MATCHERS.items():
        tp = fp = fn_ = 0
        errors = []
        for r in rows:
            pred = bool(fn(*_pair_rows(r)))
            if pred and r["label"]:
                tp += 1
            elif pred:
                fp += 1
                errors.append(("FP", r["pair_id"], r["title_a"], r["title_b"]))
            elif r["label"]:
                fn_ += 1
                errors.append(("FN", r["pair_id"], r["title_a"], r["title_b"]))
        p = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn_) if tp + fn_ else None
        f1 = 2 * p * rc / (p + rc) if p and rc else None
        res["matchers"][name] = {"tp": tp, "fp": fp, "fn": fn_, "precision": p, "recall": rc, "f1": f1,
                                 "errors": errors}
    return res


def to_markdown(res: dict) -> str:
    def f(x):
        return "–" if x is None else f"{x:.2f}"
    lines = [f"{res['n']} labeled pairs, {res['positives']} duplicates", "",
             "| Matcher | Precision | Recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    for name, m in res["matchers"].items():
        lines.append(f"| {name} | {f(m['precision'])} | {f(m['recall'])} | {f(m['f1'])} | {m['tp']} | {m['fp']} | {m['fn']} |")
    return "\n".join(lines)
