"""Offline evaluation of job ranking against the user's own relevance labels.

Labels are graded (0 not relevant, 1 okay, 2 very relevant) and stored per profile.

Labeling queue
    Jobs are drawn *stratified* across score quantiles, in a stable pseudo-random
    order, so the labeled set is not just the top of the current ranking (which
    would make every ranker look good). The queue UI hides the score to avoid
    anchoring the labeler.

Rankers compared
    rules       the explainable scoring model in scoring.py (current config)
    role_only   ablation: only the title/role match
    tfidf       lexical similarity between the profile text and the job
    embedding   semantic similarity (Gemini embeddings, cached; needs GEMINI_API_KEY)
    recency     newest first
    random      expected score of a random order (mean over seeds)

Metrics
    NDCG@k (graded gains 2^label - 1), precision@k (label >= 1), ROC AUC
    (label >= 1 vs 0), each NDCG with a bootstrap 95% confidence interval.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import re
import sqlite3
from collections import Counter
from typing import Callable

from . import db
import yaml

from .config import ROOT, deep_merge, load_preferences
from .scoring import score_job

N_BUCKETS = 5
MIN_LABELS = 30


# ------------------------------------------------------------ label queue
def _stable_key(profile: str, job_id: str) -> str:
    return hashlib.sha1(f"{profile}:{job_id}".encode()).hexdigest()


def label_queue(conn: sqlite3.Connection, profile: str, limit: int = 1) -> list[sqlite3.Row]:
    """Unlabeled, visible jobs interleaved across score quantiles (stable order)."""
    rows = conn.execute("SELECT * FROM jobs WHERE hidden = 0 AND score IS NOT NULL ORDER BY score").fetchall()
    if not rows:
        return []
    done = db.labels_for(conn, profile)
    size = math.ceil(len(rows) / N_BUCKETS)
    buckets = [sorted((r for r in rows[i:i + size] if r["id"] not in done),
                      key=lambda r: _stable_key(profile, r["id"])) for i in range(0, len(rows), size)]
    # Pick from the bucket that is least covered by existing labels, so coverage stays even.
    covered = Counter(min(i // size, len(buckets) - 1) for i, r in enumerate(rows) if r["id"] in done)
    out: list[sqlite3.Row] = []
    while len(out) < limit and any(buckets):
        b = min((i for i, bk in enumerate(buckets) if bk), key=lambda i: (covered[i], i))
        out.append(buckets[b].pop(0))
        covered[b] += 1
    return out


def label_coverage(conn: sqlite3.Connection, profile: str) -> list[dict]:
    """Labels per score quantile, from the lowest-scored fifth to the highest."""
    rows = conn.execute("SELECT id, score FROM jobs WHERE hidden = 0 AND score IS NOT NULL ORDER BY score").fetchall()
    done = db.labels_for(conn, profile)
    size = max(math.ceil(len(rows) / N_BUCKETS), 1)
    out = []
    for i in range(0, len(rows), size):
        chunk = rows[i:i + size]
        out.append({"range": f"{chunk[0]['score']:.0f}–{chunk[-1]['score']:.0f}", "total": len(chunk),
                    "labeled": sum(r["id"] in done for r in chunk)})
    return out


SHEET_COLUMNS = ["job_id", "label", "title", "company", "location", "salary", "url", "description"]


def export_label_sheet(conn: sqlite3.Connection, profile: str, n: int = 150) -> str:
    """CSV of the next `n` queue items with an empty `label` column, for labeling in Excel.
    Semicolon-separated with a BOM so Excel (Indonesian locale) opens it in columns."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(SHEET_COLUMNS)
    for r in label_queue(conn, profile, n):
        desc = re.sub(r"\s+", " ", r["description"] or "")[:600]
        w.writerow([r["id"], "", r["title"], r["company"], r["location"] or "", r["salary_text"] or "",
                    r["url"] or "", desc])
    return "\ufeff" + buf.getvalue()


def import_label_sheet(conn: sqlite3.Connection, profile: str, text: str) -> dict:
    """Read a filled sheet back. Blank labels are skipped; anything but 0/1/2 is reported."""
    text = text.lstrip("\ufeff")
    delim = ";" if text.split("\n", 1)[0].count(";") >= text.split("\n", 1)[0].count(",") else ","
    saved, skipped, errors = 0, 0, []
    for i, row in enumerate(csv.DictReader(io.StringIO(text), delimiter=delim), start=2):
        raw = (row.get("label") or "").strip()
        if not raw:
            skipped += 1
            continue
        try:
            db.set_label(conn, (row.get("job_id") or "").strip(), profile, int(float(raw)), "csv")
            saved += 1
        except (ValueError, KeyError) as e:
            errors.append(f"baris {i}: {e}")
    return {"saved": saved, "skipped": skipped, "errors": errors}


# ---------------------------------------------------------------- metrics
def ndcg_at_k(ranked_labels: list[int], k: int) -> float:
    def dcg(ls):
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ls[:k]))
    ideal = dcg(sorted(ranked_labels, reverse=True))
    return dcg(ranked_labels) / ideal if ideal else 0.0


def precision_at_k(ranked_labels: list[int], k: int) -> float:
    top = ranked_labels[:k]
    return sum(g >= 1 for g in top) / len(top) if top else 0.0


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    """Probability that a relevant job (label >= 1) outscores an irrelevant one; ties count half."""
    pos = [s for s, g in zip(scores, labels) if g >= 1]
    neg = [s for s, g in zip(scores, labels) if g == 0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _rank(scores: list[float], labels: list[int], tiebreak: list[str]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], tiebreak[i]))
    return [labels[i] for i in order]


def _metrics(scores, labels, ids, k) -> dict:
    ranked = _rank(scores, labels, ids)
    return {"ndcg": ndcg_at_k(ranked, k), "precision": precision_at_k(ranked, k), "auc": roc_auc(scores, labels)}


def bootstrap_ci(scores, labels, ids, k, n=500, seed=7) -> dict[str, tuple[float, float]]:
    """95% percentile intervals for NDCG@k and AUC, resampling labeled jobs with replacement."""
    rng = random.Random(seed)
    nd, au = [], []
    idx = range(len(labels))
    for _ in range(n):
        s = rng.choices(idx, k=len(labels))
        sc, lb = [scores[i] for i in s], [labels[i] for i in s]
        # suffix keeps duplicated rows distinct in the tie-break
        nd.append(ndcg_at_k(_rank(sc, lb, [f"{ids[i]}:{j}" for j, i in enumerate(s)]), k))
        a = roc_auc(sc, lb)
        if a is not None:
            au.append(a)

    def pct(v):
        v.sort()
        return (v[int(0.025 * len(v))], v[max(int(0.975 * len(v)) - 1, 0)]) if v else None
    return {"ndcg": pct(nd), "auc": pct(au)}


def paired_delta(a, b, labels, ids, k, n=1000, seed=7) -> dict:
    """Paired bootstrap of NDCG@k(a) - NDCG@k(b) on the same resamples: a fair answer to
    'is ranker a better than b?' even when their separate intervals overlap."""
    rng = random.Random(seed)
    d = []
    for _ in range(n):
        s = rng.choices(range(len(labels)), k=len(labels))
        lb = [labels[i] for i in s]
        if not any(lb):
            continue
        tb = [f"{ids[i]}:{j}" for j, i in enumerate(s)]
        d.append(ndcg_at_k(_rank([a[i] for i in s], lb, tb), k) - ndcg_at_k(_rank([b[i] for i in s], lb, tb), k))
    d.sort()
    return {"mean": sum(d) / len(d), "ci": (d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]),
            "p_better": sum(x > 0 for x in d) / len(d)}


BASELINE_DIR = ROOT / "config" / "baselines"


def baselines() -> dict[str, dict]:
    """Frozen earlier rule sets (config/baselines/*.yaml) to compare the current rules against."""
    out = {}
    for p in sorted(BASELINE_DIR.glob("*.yaml")) if BASELINE_DIR.exists() else []:
        out[f"rules_{p.stem}"] = yaml.safe_load(p.read_text(encoding="utf-8"))
    return out


# ---------------------------------------------------------------- rankers
_TOKEN = re.compile(r"[a-z][a-z0-9+#.]*")


def _tokens(text: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN.findall((text or "").lower()) if len(t) > 1]


def profile_text(prefs: dict) -> str:
    """The profile as a short document: what the user is looking for."""
    roles = " ".join(r.get("label", "") + " " + re.sub(r"[^a-z ]+", " ", r["pattern"].lower())
                     for r in prefs["roles"])
    return " ".join([*prefs["search"]["terms"], roles, *prefs["my_skills"]])


def job_text(row) -> str:
    return f"{row['title']}. {row['title']}. {row['company']}. {row['location'] or ''}. {(row['description'] or '')[:4000]}"


def tfidf_scores(rows, prefs) -> list[float]:
    docs = [Counter(_tokens(job_text(r))) for r in rows]
    query = Counter(_tokens(profile_text(prefs)))
    df = Counter(t for d in docs for t in d)
    n = len(docs)

    def vec(c):
        return {t: (1 + math.log(f)) * math.log((n + 1) / (df.get(t, 0) + 1)) for t, f in c.items()}

    q = vec(query)
    qn = math.sqrt(sum(v * v for v in q.values())) or 1
    out = []
    for d in docs:
        v = vec(d)
        dot = sum(q[t] * v[t] for t in q if t in v)
        out.append(dot / (qn * (math.sqrt(sum(x * x for x in v.values())) or 1)))
    return out


EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Gemini embeddings in batches. Separate function so tests can replace it."""
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    out = []
    for i in range(0, len(texts), 50):
        resp = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + 50],
                                           config={"output_dimensionality": 768})
        out += [e.values for e in resp.embeddings]
    return out


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / ((math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))) or 1)


def embedding_scores(conn, rows, prefs) -> list[float]:
    """Cosine similarity between the profile and each job; job vectors are cached in SQLite."""
    cached = {r["job_id"]: json.loads(r["vector"]) for r in conn.execute(
        "SELECT job_id, vector FROM embeddings WHERE model = ?", (EMBED_MODEL,))}
    missing = [r for r in rows if r["id"] not in cached]
    if missing:
        for r, v in zip(missing, _embed_texts([job_text(r) for r in missing])):
            cached[r["id"]] = v
            conn.execute("INSERT INTO embeddings (job_id, model, vector) VALUES (?,?,?) ON CONFLICT (job_id, model) "
                         "DO UPDATE SET vector = excluded.vector", (r["id"], EMBED_MODEL, json.dumps(v)))
        conn.commit()
    q = _embed_texts([profile_text(prefs)])[0]
    return [_cosine(q, cached[r["id"]]) for r in rows]


def _without(b: dict, drop: set[str] | None = None, keep: set[str] | None = None) -> float:
    """Re-total a breakdown with some components removed. Valid because the total is
    (sum of components) x (multipliers), so the multiplier is total / sum."""
    parts = {k: p["score"] for k, p in b["parts"].items()}
    full = sum(parts.values())
    mult = b["total"] / full if full else 0.0
    kept = sum(v for k, v in parts.items() if (keep is None or k in keep) and k not in (drop or set()))
    return kept * mult


def _recency(rows) -> list[float]:
    def key(r):
        d = r["date_posted"] or r["first_seen"] or ""
        return float(re.sub(r"\D", "", d)[:8] or 0)
    return [key(r) for r in rows]


# ------------------------------------------------------------- evaluation
ABLATIONS = ["role_fit", "internship", "location", "paid", "company", "skill_match", "goal_bonus"]
RANKER_LABEL = {"rules": "Rules (Offerpath)", "rules_v1": "Rules v1 (sebelum gate)", "role_only": "Role match saja", "tfidf": "TF-IDF",
                "embedding": "Embedding (Gemini)", "ltr": "Bobot hasil belajar (LTR)",
                "cv_semantic": "Kemiripan CV (embedding lokal)", "recency": "Terbaru dulu", "random": "Acak"}


def evaluate(conn: sqlite3.Connection, profile: str | None = None, k: int = 10, embeddings: bool | None = None,
             save: bool = True, split: str | None = None, cv_semantic: bool = False) -> dict:
    """`split`: 'dev', 'test' or None for every label. Report test numbers; tune on dev."""
    prefs = load_preferences(profile)
    pid = prefs["profile"]["id"]
    rows = db.labeled_jobs(conn, pid, split)
    labels = [r["label"] for r in rows]
    ids = [r["id"] for r in rows]
    result = {"profile": pid, "split": split or "all", "n": len(rows), "k": k, "label_counts": {str(g): labels.count(g) for g in (0, 1, 2)},
              "rankers": {}, "ablation": {}, "notes": []}
    if len(rows) < 2:
        result["notes"].append("Belum cukup label.")
        return result

    breakdowns = [score_job(db.row_to_job(r), prefs) for r in rows]  # scored once, re-totalled below
    rankers: dict[str, Callable[[], list[float]]] = {
        "rules": lambda: [b["total"] for b in breakdowns],
        "role_only": lambda: [_without(b, keep={"role_fit"}) for b in breakdowns],
        "tfidf": lambda: tfidf_scores(rows, prefs),
        "recency": lambda: _recency(rows),
    }
    for name, spec in baselines().items():
        old = deep_merge(prefs, spec.get("overrides", {}))
        rankers[name] = lambda old=old: [score_job(db.row_to_job(r), old)["total"] for r in rows]
    from . import ltr  # numpy-only, imported lazily to keep `evaluate` light
    model = ltr.load_model(conn, pid)
    if model:
        rankers["ltr"] = lambda: ltr.scores(model, rows, prefs)
        if split != "test":
            result["notes"].append("LTR dilatih pada label dev: angkanya di dev/all bukan out-of-sample. "
                                   "Bandingkan di test set.")
    if cv_semantic:  # local model; opt-in because the first run downloads ~220 MB
        from . import cover_letter, matching
        cv = cover_letter.load_cv()
        if cv:
            rankers["cv_semantic"] = lambda: [m["score"] for m in matching.match(conn, rows, cv)]
        else:
            result["notes"].append("cv_semantic dilewati: belum ada CV tersimpan.")
    if embeddings is None:
        embeddings = bool(os.getenv("GEMINI_API_KEY"))
    if embeddings:
        rankers["embedding"] = lambda: embedding_scores(conn, rows, prefs)
    else:
        result["notes"].append("Embedding dilewati: GEMINI_API_KEY belum diisi.")

    computed: dict[str, list[float]] = {}
    for name, fn in rankers.items():
        try:
            scores = computed[name] = fn()
        except Exception as e:  # e.g. embedding quota; the other rankers still run
            result["notes"].append(f"{name} gagal: {type(e).__name__}: {e}"[:200])
            continue
        m = _metrics(scores, labels, ids, k)
        ci = bootstrap_ci(scores, labels, ids, k)
        m["ndcg_ci"], m["auc_ci"] = ci["ndcg"], ci["auc"]
        result["rankers"][name] = m

    if "ltr" in computed and "rules" in computed:
        result["ltr_vs_rules"] = paired_delta(computed["ltr"], computed["rules"], labels, ids, k)

    rng = random.Random(0)
    rand = [_metrics([rng.random() for _ in rows], labels, ids, k) for _ in range(200)]
    result["rankers"]["random"] = {key: sum(m[key] or 0 for m in rand) / len(rand) for key in ("ndcg", "precision")}
    result["rankers"]["random"]["auc"] = 0.5

    # Ablation: switch one component off and measure the drop in NDCG@k.
    base = result["rankers"].get("rules", {}).get("ndcg")
    for part in ABLATIONS:
        if base is None or not prefs["weights"].get(part):
            continue
        ablated = [_without(b, drop={part}) for b in breakdowns]
        result["ablation"][part] = _metrics(ablated, labels, ids, k)["ndcg"] - base

    if len(rows) < MIN_LABELS:
        result["notes"].append(f"Baru {len(rows)} label: interval kepercayaan masih lebar, "
                               f"target minimal {MIN_LABELS}–150.")
    if save:
        db.save_eval_run(conn, pid, len(rows), result)
    return result


def to_markdown(result: dict) -> str:
    k = result["k"]
    lines = [f"Profile `{result['profile']}` · {result.get('split', 'all')} set · {result['n']} labeled jobs "
             f"(0: {result['label_counts']['0']}, 1: {result['label_counts']['1']}, 2: {result['label_counts']['2']})",
             "", f"| Ranker | NDCG@{k} | 95% CI | Precision@{k} | ROC AUC | AUC 95% CI |", "|---|---|---|---|---|---|"]
    for name, m in sorted(result["rankers"].items(), key=lambda x: -x[1]["ndcg"]):
        ci = f"{m['ndcg_ci'][0]:.2f}–{m['ndcg_ci'][1]:.2f}" if "ndcg_ci" in m else "—"
        auc = f"{m['auc']:.2f}" if m.get("auc") is not None else "—"
        aci = f"{m['auc_ci'][0]:.2f}–{m['auc_ci'][1]:.2f}" if m.get("auc_ci") else "—"
        lines.append(f"| {name} | {m['ndcg']:.3f} | {ci} | {m['precision']:.2f} | {auc} | {aci} |")
    if result["ablation"]:
        lines += ["", f"Ablation (change in NDCG@{k} when one component is switched off):", ""]
        lines += [f"- `{p}`: {d:+.3f}" for p, d in sorted(result["ablation"].items(), key=lambda x: x[1])]
    if result.get("ltr_vs_rules"):
        d = result["ltr_vs_rules"]
        lines += ["", f"LTR vs rules, paired bootstrap: ΔNDCG@{k} {d['mean']:+.3f} "
                      f"(95% CI {d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}), P(LTR better) = {d['p_better']:.2f}"]
    return "\n".join(lines)
