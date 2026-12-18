"""Explainable job scoring.

Every job gets a 0–100 score (+ bonus) built from independent components. Each
component carries a human-readable reason, so the UI can show *why* a job ranks
where it does instead of a black-box number. All rules and weights come from
config/base.yaml + the active profile. Reason strings are Indonesian because the UI is.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .config import load_preferences
from .models import Job

FLAG_LABEL = {  # flag code → UI label
    "off_target_role": "role kurang relevan",
    "senior": "senior",
    "unpaid": "unpaid",
    "not_internship": "bukan magang",
    "abroad": "luar negeri",
    "foreign_remote": "remote luar negeri",
    "outside_area": "di luar area target",
}


@lru_cache(maxsize=512)
def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


# ------------------------------------------------------------------ salary
_AMOUNT = re.compile(r"(\d+(?:[.,]\d+)*)\s*(juta|jt|k|rb|ribu)?\b", re.I)
# Pay stated inside a description: "uang saku Rp 2.500.000", "salary: IDR 5-7 juta".
_DESC_PAY = re.compile(r"(?:uang saku|gaji|salary|allowance|stipend|insentif|honor)[^\n]{0,25}?"
                       r"((?:rp\.?|idr)\s?\d[\d.,]*(?:\s*(?:-|–|s/?d|sampai)\s*(?:rp\.?|idr)?\s?\d[\d.,]*)?"
                       r"\s*(?:juta|jt|rb|ribu)?)", re.I)


def _number(raw: str, unit: str) -> float:
    s = raw
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):    # 3.000.000 / 3,000,000 → thousands separators
        s = re.sub(r"[.,]", "", s)
    else:                                           # 3,5 / 21696538.73 → decimal
        s = s.replace(",", ".")
        if s.count(".") > 1:
            s = s.replace(".", "")
    n = float(s)
    unit = (unit or "").lower()
    return n * (1e6 if unit in ("juta", "jt") else 1e3 if unit in ("k", "rb", "ribu") else 1)


def monthly_idr(text: str) -> float | None:
    """Midpoint of a pay range in rupiah per month, or None if no rupiah amount is stated.
    Foreign currencies return None: those roles are abroad and gated separately."""
    if not text or not re.search(r"\b(idr|rp\.?)|\d\s*(juta|jt)\b", text, re.I):
        return None
    if re.search(r"[$€£]|\b(usd|sgd|eur|myr)\b", text, re.I):
        return None
    nums = []
    for raw, unit in _AMOUNT.findall(text):
        try:
            nums.append(_number(raw, unit))
        except ValueError:
            continue
    # "5-7 juta": the unit after the second number applies to the first too.
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:-|–|s/?d|sampai)\s*(?:rp\.?\s?)?(\d+(?:[.,]\d+)?)\s*(juta|jt)\b", text, re.I)
    if m:
        nums = [_number(m.group(1), m.group(3)), _number(m.group(2), m.group(3))]
    nums = [n for n in nums if 1e5 <= n <= 5e8]     # drop years, counts and nonsense
    if not nums:
        return None
    pay = sum(nums[:2]) / len(nums[:2])
    if re.search(r"/\s*(year|tahun)|per (year|annum|tahun)|annual", text, re.I):
        pay /= 12
    elif re.search(r"/\s*(day|hari)|per (day|hari)|harian", text, re.I):
        pay *= 22
    return pay if 3e5 <= pay <= 2e8 else None


def salary_level(pay: float, bands: list[list[float]]) -> float:
    """Linear interpolation over (monthly IDR, score) bands, clamped at both ends."""
    if pay <= bands[0][0]:
        return bands[0][1]
    for (x0, y0), (x1, y1) in zip(bands, bands[1:]):
        if pay <= x1:
            return y0 + (y1 - y0) * (pay - x0) / (x1 - x0)
    return bands[-1][1]


def _juta(pay: float) -> str:
    return f"Rp{pay / 1e6:.1f} jt".replace(".0 jt", " jt").replace(".", ",")


def _word_rx(name: str) -> re.Pattern:
    # Word boundaries so "ey" doesn't match "money" and "lg" doesn't match "algorithm".
    return _rx(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])")


def _role_fit(title: str, desc: str, prefs: dict) -> tuple[float, str, str]:
    """(fit 0..1, label, where). Title matches count fully, description matches half."""
    if prefs.get("role_exclude") and _rx(prefs["role_exclude"]).search(title):
        return 0.0, "Non-teknis", "judul"
    best, label, where = 0.0, "Lainnya", ""
    for r in prefs["roles"]:
        if r["fit"] > best and _rx(r["pattern"]).search(title):
            best, label, where = r["fit"], r["label"], "judul"
    if best == 0:
        for r in prefs["roles"]:
            if r["fit"] / 2 > best and _rx(r["pattern"]).search(desc):
                best, label, where = r["fit"] / 2, r["label"], "deskripsi"
    return best, label, where


def score_job(job: Job, prefs: dict | None = None) -> dict:
    prefs = prefs or load_preferences()
    w = prefs["weights"]
    title, desc = job.title or "", job.description or ""
    full = f"{title}\n{job.company}\n{job.location}\n{job.salary_text}\n{desc}"
    parts: dict[str, dict] = {}

    # 1) Role fit
    best, label, where = _role_fit(title, desc, prefs)
    reason = (f"{label} (dari {where})" if label != "Non-teknis" else "Judul non-teknis (sales/ops/dll.)") \
        if where else "Tidak ada kata kunci role AI/data"
    parts["role_fit"] = {"score": w["role_fit"] * best, "reason": reason}

    # 2) Internship (+ senior penalty applied at the end)
    intern_rx = _rx(prefs["internship"])
    is_intern = bool(intern_rx.search(f"{title}\n{desc[:600]}"))
    is_senior = bool(_rx(prefs["seniority_penalty"]).search(title)) and not intern_rx.search(title)
    parts["internship"] = {"score": w["internship"] if is_intern else 0,
                           "reason": "Program magang/intern" if is_intern else "Bukan lowongan magang"}

    # 3) Location — best matching tier wins
    loc_text = f"{job.location} {'remote' if job.is_remote else ''}"
    loc_best, loc_reason = 0.0, "Di luar area target"
    for rule in prefs["locations"]:
        m = _rx(rule["pattern"]).search(loc_text)
        if m and rule["score"] > loc_best:
            loc_best, loc_reason = rule["score"], f"Cocok: {m.group(0)}"
    if loc_best == 0 and not job.location.strip():
        loc_best, loc_reason = 0.4, "Lokasi tidak disebut"
    # Abroad = names a foreign place, or names a place that isn't Indonesian at all. The second
    # rule matters: a list of foreign cities is never complete ("São Paulo (remote)").
    domestic_rx = _rx(prefs.get("domestic_location", "indonesia|jakarta|bekasi|bandung|karawang"))
    place = _rx(r"\b(remote|wfh|work from home|anywhere|hybrid|on-?site|full[- ]?time)\b|[^\w]").sub(" ", job.location)
    abroad = not domestic_rx.search(job.location) and bool(
        (prefs.get("foreign_location") and _rx(prefs["foreign_location"]).search(job.location))
        or (prefs.get("domestic_location") and place.strip()))
    # A bare country name says as little as no location at all.
    unknown_loc = not job.location.strip() or bool(re.fullmatch(r"\W*indonesia\W*", job.location, re.I))
    foreign_remote = abroad and loc_best > prefs.get("foreign_cap", 1.0)
    if foreign_remote:
        loc_best, loc_reason = prefs["foreign_cap"], "Remote tapi berbasis luar negeri"
    elif abroad:
        loc_reason = "Luar negeri (watchlist Silicon Valley)"
    parts["location"] = {"score": w["location"] * loc_best, "reason": loc_reason}

    # 4) Paid? Negative evidence beats positive evidence.
    pc = prefs["paid"]
    neg, pos = _rx(pc["negative"]).search(full), _rx(pc["positive"]).search(full)
    pay = None
    if neg:
        paid, paid_score, paid_reason = "unpaid", 0.0, f"Indikasi tidak dibayar: '{neg.group(0)}'"
    elif pos or job.salary_text:
        paid = "paid"
        stated = job.salary_text or ""
        if not monthly_idr(stated):
            m = _DESC_PAY.search(job.description or "")
            stated = m.group(1) if m else stated
        pay = monthly_idr(stated)
        bands = pc.get("salary_bands")
        if pay and bands:
            paid_score = salary_level(pay, bands)
            paid_reason = f"Gaji ±{_juta(pay)}/bulan"
        else:
            paid_score = pc.get("paid_unknown_amount", 1.0)
            paid_reason = f"Ada kompensasi: '{(pos.group(0) if pos else job.salary_text)[:40]}' (nominal tidak disebut)"
    else:
        paid, paid_score, paid_reason = "unknown", pc["unknown_score"], "Tidak disebut — tanyakan saat interview"
    parts["paid"] = {"score": w["paid"] * paid_score, "reason": paid_reason}

    # 5) Company tier
    comp = prefs["companies"]
    comp_score, tier, comp_reason = comp["unknown_score"], "unknown", "Belum ada di daftar — riset manual"
    for tier_name in ("tier1", "tier2"):
        hit = next((n for n in comp[tier_name]["names"] if _word_rx(n).search(job.company or "")), None)
        if hit:
            comp_score, tier = comp[tier_name]["score"], tier_name
            comp_reason = ("Perusahaan besar / global" if tier_name == "tier1" else "Startup potensial") + f" ({hit})"
            break
    parts["company"] = {"score": w["company"] * comp_score, "reason": comp_reason}

    # 6) Skill match — 4 matching skills already counts as full marks
    matched = [s for s in prefs["my_skills"] if _word_rx(s).search(full)]
    parts["skill_match"] = {"score": w["skill_match"] * min(len(matched) / 4, 1.0),
                            "reason": ", ".join(matched) or "Tidak ada skill kamu yang disebut"}

    # 7) Career-goal bonus — defined by the profile (e.g. "Silicon Valley runway")
    hits = [g for g in prefs["goal"]["signals"] if _rx(g["pattern"]).search(full)]
    parts["goal_bonus"] = {"score": w["goal_bonus"] * min(sum(g["points"] for g in hits), 1.0),
                           "reason": ", ".join(g["label"] for g in hits) or "—"}

    # Role relevance scales the context components: a non-AI internship at a big
    # company near home must not outrank an ML internship slightly further away.
    relevance = 0.5 + 0.5 * best
    for k in ("internship", "location", "paid", "company"):
        parts[k]["score"] *= relevance

    total = sum(p["score"] for p in parts.values())
    flags = []
    if best < 0.5:
        flags.append("off_target_role")
    if is_senior:
        total *= 0.4
        flags.append("senior")
    if paid == "unpaid":
        flags.append("unpaid")
    gate = prefs.get("location_gate")
    if gate:  # v2: location multiplies the whole score
        if abroad and not foreign_remote:
            total *= gate.get("abroad", 1.0)
            flags.append("abroad")
        elif foreign_remote:
            total *= gate.get("foreign_remote", 1.0)
            flags.append("foreign_remote")
        elif unknown_loc:
            total *= gate.get("unknown", 1.0)
        elif loc_best == 0:
            total *= gate.get("elsewhere", 1.0)
            flags.append("outside_area")
    elif abroad and loc_best == 0:  # v1 behaviour (kept for baseline comparisons)
        total *= prefs.get("foreign_multiplier", 1.0)
        flags.append("abroad")
    if not is_intern:
        total *= prefs.get("non_internship_multiplier", 1.0)
        flags.append("not_internship")

    return {
        "total": round(total, 1),
        "role_label": label,
        "tier": tier,
        "paid": paid,
        "salary_idr": pay if paid == "paid" else None,
        "flags": flags,
        "matched_skills": matched,
        "profile": prefs.get("profile", {}).get("id"),
        "parts": {k: {"score": round(v["score"], 1), "reason": v["reason"]} for k, v in parts.items()},
    }


GRADES = [(75, "A", "Prioritas — daftar minggu ini"), (60, "B", "Layak didaftar"),
          (45, "C", "Cadangan"), (0, "D", "Skip kecuali sangat tertarik")]


def grade(total: float) -> tuple[str, str]:
    """(letter, advice)."""
    return next((g, txt) for cut, g, txt in GRADES if total >= cut)
