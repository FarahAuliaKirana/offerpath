"""Learning to rank: fit the component weights from relevance labels.

The hand-written rules already produce an explainable breakdown per job. Instead of
replacing that with a black box, this learns *how much each component should count*:

    features  = each component as a fraction of its maximum (0..1), the log of the
                multiplier the gates applied, and the gate flags
    model     = pairwise logistic regression (RankNet with a linear scorer): for every
                pair of jobs with different labels, the better one should score higher
    training  = dev labels only; L2 strength chosen by stratified 5-fold
                cross-validation on dev; the test split is never touched while fitting

Because the scorer stays linear in the same components, the learned model is as
explainable as the rules: it is a new weight table, and the UI can show it as one.
"""
from __future__ import annotations

import json
import math
import random
import sqlite3
from datetime import datetime, timezone

import numpy as np

from . import db
from .config import load_preferences
from .db import row_to_job
from .scoring import score_job

COMPONENTS = ["role_fit", "internship", "location", "paid", "company", "skill_match", "goal_bonus"]
FLAGS = ["abroad", "foreign_remote", "outside_area", "senior", "not_internship", "unpaid", "off_target_role"]
FEATURES = COMPONENTS + ["log_gate"] + [f"flag:{f}" for f in FLAGS]
MODEL_KEY = "ltr_model:{profile}"


def features(b: dict, weights: dict) -> list[float]:
    """One row of the design matrix from a score breakdown."""
    parts = b["parts"]
    comp = [parts.get(c, {}).get("score", 0.0) / weights[c] if weights.get(c) else 0.0 for c in COMPONENTS]
    raw = sum(p["score"] for p in parts.values())
    gate = b["total"] / raw if raw else 1.0
    flags = set(b.get("flags", []))
    return comp + [math.log(max(gate, 1e-3))] + [float(f in flags) for f in FLAGS]


def _pairs(y: np.ndarray) -> np.ndarray:
    """Index pairs (i, j) with y[i] > y[j]."""
    hi, lo = np.where(y[:, None] > y[None, :])
    return np.stack([hi, lo], axis=1)


# Sign constraints: a better component may never lower the score and a penalty flag may
# never raise it. Without them the model learns from correlations in a small sample
# (top-tier companies in the labels are mostly abroad → "company" turns negative), which
# would contradict what the user explicitly asked to prioritise.
SIGN = np.array([1.0] * len(COMPONENTS) + [1.0] + [-1.0] * len(FLAGS))


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 500, lr: float = 0.5,
        monotone: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairwise logistic loss + L2, projected gradient descent on standardised features.
    Returns (weights on standardised features, mean, std)."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    P = _pairs(y)
    if len(P) == 0:
        raise ValueError("Butuh label dengan nilai berbeda (mis. 0 dan 2) untuk dilatih.")
    D = Z[P[:, 0]] - Z[P[:, 1]]                  # better minus worse
    gap = (y[P[:, 0]] - y[P[:, 1]]).astype(float)  # a 2-vs-0 pair counts double
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        m = D @ w
        g = -(D * (gap / (1 + np.exp(m)))[:, None]).sum(0) / gap.sum() + l2 * w / len(Z)
        w -= lr * g
        if monotone:
            w = np.where(w * SIGN < 0, 0.0, w)   # project onto the allowed signs
    return w, mu, sd


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    return ((X - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["w"])


def _ndcg(scores, labels, k=10) -> float:
    from .evaluate import ndcg_at_k
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return ndcg_at_k([labels[i] for i in order], k)


def choose_l2(X: np.ndarray, y: np.ndarray, grid=(0.1, 1, 10, 100), folds: int = 5, seed: int = 0,
              monotone: bool = True) -> tuple[float, dict]:
    """K-fold on dev, stratified so every fold gets positives. Picks the L2 with the best
    mean NDCG@10 on the held-out folds."""
    rng = random.Random(seed)
    idx_by_label = {g: [i for i in range(len(y)) if y[i] == g] for g in set(y.tolist())}
    fold_of = np.zeros(len(y), dtype=int)
    for idxs in idx_by_label.values():
        rng.shuffle(idxs)
        for n, i in enumerate(idxs):
            fold_of[i] = n % folds
    cv = {}
    for l2 in grid:
        vals = []
        for f in range(folds):
            tr, te = fold_of != f, fold_of == f
            if len(set(y[te].tolist())) < 2 or len(set(y[tr].tolist())) < 2:
                continue
            w, mu, sd = fit(X[tr], y[tr], l2, monotone=monotone)
            s = ((X[te] - mu) / sd) @ w
            vals.append(_ndcg(s.tolist(), y[te].tolist()))
        cv[l2] = float(np.mean(vals)) if vals else float("nan")
    best = max(cv, key=lambda k: (cv[k], -k))   # ties → stronger regularisation
    return best, cv


def _matrix(rows, prefs) -> np.ndarray:
    return np.array([features(score_job(row_to_job(r), prefs), prefs["weights"]) for r in rows])


def train(conn: sqlite3.Connection, profile: str | None = None, save: bool = True, monotone: bool = True) -> dict:
    """Fit on the dev split of the profile's labels and store the model in `meta`."""
    prefs = load_preferences(profile)
    pid = prefs["profile"]["id"]
    rows = db.labeled_jobs(conn, pid, "dev")
    if len(rows) < 20:
        raise ValueError(f"Baru {len(rows)} label dev; butuh minimal 20 untuk melatih.")
    X, y = _matrix(rows, prefs), np.array([r["label"] for r in rows])
    l2, cv = choose_l2(X, y, monotone=monotone)
    w, mu, sd = fit(X, y, l2, monotone=monotone)
    model = {"profile": pid, "features": FEATURES, "w": w.tolist(), "mean": mu.tolist(), "std": sd.tolist(),
             "l2": l2, "cv_ndcg": cv, "monotone": monotone, "n_train": len(rows), "trained_at": datetime.now(timezone.utc).isoformat()}
    if save:
        conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (MODEL_KEY.format(profile=pid), json.dumps(model)))
        conn.commit()
    return model


def load_model(conn: sqlite3.Connection, profile: str) -> dict | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (MODEL_KEY.format(profile=profile),)).fetchone()
    return json.loads(row["value"]) if row else None


def scores(model: dict, rows, prefs) -> list[float]:
    return predict(model, _matrix(rows, prefs)).tolist()


def weight_table(model: dict) -> list[dict]:
    """Learned effect per feature, in 'score points per 1 std' — comparable across features."""
    return sorted(({"feature": f, "weight": round(wt, 3)} for f, wt in zip(model["features"], model["w"])),
                  key=lambda d: -abs(d["weight"]))
