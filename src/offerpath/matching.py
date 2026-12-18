"""Semantic CV ↔ job matching with a local multilingual embedding model.

Keyword rules see "PyTorch" and "pytorch"; they don't see that "built an on-device LLM
assistant" is evidence for "GenAI engineer intern", or that "deteksi objek" is computer
vision. Embeddings close that gap.

- Model: paraphrase-multilingual-MiniLM-L12-v2 through fastembed (ONNX, CPU, ~220 MB,
  Indonesian + English). It runs locally: the CV never leaves the machine and no API
  key is needed.
- The CV is not embedded as one blob. Each evidence item from `cover_letter.parse_cv`
  (one project bullet, with its project's tech line) is embedded separately, so a job
  can match one strong project instead of the average of everything.
- A job is embedded as title + the start of its description.
- Match = mean of the two best cosine similarities between the job and the CV evidence.
  The best item is kept as the explanation ("closest CV evidence: TANGGAP — on-device
  Gemma inference…").

Vectors are cached in the `embeddings` table keyed by (job_id, model), so each job is
embedded once. CV vectors are recomputed when the CV text changes (cheap: ~30 items).
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np

from . import db

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
JOB_CHARS = 1200   # title + description head; the model truncates at 128 word pieces anyway
TOP = 2


@lru_cache(maxsize=2)
def _model(name: str = MODEL):
    from fastembed import TextEmbedding

    from . import config
    # Cache the model next to the data (a volume in Docker), not in a temp dir that is wiped.
    return TextEmbedding(name, cache_dir=str(config.DATA_DIR / "models"))


def available() -> bool:
    try:
        import fastembed  # noqa: F401
        return True
    except ImportError:
        return False


def embed(texts: list[str], model: str = MODEL) -> np.ndarray:
    """L2-normalised vectors, one row per text."""
    if not texts:
        return np.zeros((0, 384))
    v = np.array(list(_model(model).embed(texts, batch_size=32)))
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-9)


def job_text(row) -> str:
    return f"{row['title']}. {(row['description'] or '')[:JOB_CHARS]}"


def job_vectors(conn, rows, model: str = MODEL) -> np.ndarray:
    """Vectors for these jobs, embedding (and caching) only the ones not seen before."""
    ids = [r["id"] for r in rows]
    cached = {}
    for chunk in range(0, len(ids), 500):
        part = ids[chunk:chunk + 500]
        q = f"SELECT job_id, vector FROM embeddings WHERE model = ? AND job_id IN ({','.join('?' * len(part))})"
        cached.update({r["job_id"]: json.loads(r["vector"]) for r in conn.execute(q, (model, *part))})
    missing = [r for r in rows if r["id"] not in cached]
    if missing:
        vecs = embed([job_text(r) for r in missing], model)
        for r, v in zip(missing, vecs):
            vec = [round(float(x), 5) for x in v]
            cached[r["id"]] = vec
            conn.execute("INSERT INTO embeddings (job_id, model, vector) VALUES (?,?,?) ON CONFLICT (job_id, model) "
                         "DO UPDATE SET vector = excluded.vector", (r["id"], model, json.dumps(vec)))
        conn.commit()
    return np.array([cached[i] for i in ids]) if ids else np.zeros((0, 384))


def cv_evidence(cv: str):
    from .cover_letter import parse_cv
    items = [e for e in parse_cv(cv) if e.kind in ("project", "summary")]
    return items, [f"{e.context or e.source}: {e.text}" for e in items]


@lru_cache(maxsize=4)
def _cv_vectors(cv_hash: str, texts: tuple[str, ...], model: str) -> np.ndarray:
    return embed(list(texts), model)


def cv_vectors(cv: str, model: str = MODEL):
    items, texts = cv_evidence(cv)
    key = hashlib.sha1(cv.encode()).hexdigest()
    return items, _cv_vectors(key, tuple(texts), model)


def match(conn, rows, cv: str, model: str = MODEL) -> list[dict]:
    """For each job: similarity to the CV (mean of top-2 evidence cosines) and the best evidence."""
    items, C = cv_vectors(cv, model)
    if not len(items) or not rows:
        return [{"score": 0.0, "evidence": None} for _ in rows]
    J = job_vectors(conn, rows, model)
    S = J @ C.T                                     # jobs × evidence
    top = np.sort(S, axis=1)[:, -TOP:]
    best = S.argmax(1)
    return [{"score": float(top[i].mean()), "evidence": {"source": items[best[i]].source,
                                                         "text": items[best[i]].text,
                                                         "similarity": round(float(S[i, best[i]]), 3)}}
            for i in range(len(rows))]


def top_evidence(conn, row, cv: str, k: int = 3, model: str = MODEL) -> list[dict]:
    """The k CV evidence items closest to one job, for the 'why does my CV fit' panel."""
    items, C = cv_vectors(cv, model)
    if not len(items):
        return []
    s = job_vectors(conn, [row], model)[0] @ C.T
    out, seen = [], set()
    for i in np.argsort(-s):
        if items[i].source in seen:      # one item per project keeps the list varied
            continue
        seen.add(items[i].source)
        out.append({"source": items[i].source, "text": items[i].text, "similarity": round(float(s[i]), 3)})
        if len(out) == k:
            break
    return out
