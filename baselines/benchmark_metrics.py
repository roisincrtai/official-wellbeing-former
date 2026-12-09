from __future__ import annotations

import numpy as np

from scipy.stats import kendalltau

from helpers import _linear_weighted_kappa

def _confusion(a: np.ndarray, p: np.ndarray, K: int) -> np.ndarray:
    cm = np.zeros((K, K), dtype=np.int64)
    for ta, tp in zip(a, p):
        cm[int(ta), int(tp)] += 1
    return cm

def kendall_tau_b(a: np.ndarray, p: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    tau = kendalltau(a, p, variant="b").correlation
    return float(tau) if tau == tau else 0.0

def average_precision(scores, gold) -> float:
    scores = np.asarray(scores, float); gold = np.asarray(gold, float)
    ng = gold.sum()
    if ng <= 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    g = gold[order]
    cum = np.cumsum(g)
    ranks = np.arange(1, len(g) + 1)
    return float((cum / ranks * g).sum() / ng)

def r_precision(scores, gold) -> float:
    scores = np.asarray(scores, float); gold = np.asarray(gold, float)
    k = int(round(gold.sum()))
    if k <= 0:
        return float("nan")
    top = np.argsort(-scores, kind="stable")[:k]
    return float(gold[top].sum() / k)

def reciprocal_rank(scores, gold) -> float:
    scores = np.asarray(scores, float); gold = np.asarray(gold, float)
    if gold.sum() <= 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    hits = np.nonzero(gold[order] > 0)[0]
    return float(1.0 / (hits[0] + 1)) if hits.size else 0.0

def ndcg(scores, gold) -> float:
    scores = np.asarray(scores, float); gold = np.asarray(gold, float)
    ng = int(round(gold.sum()))
    if ng <= 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    g = gold[order]
    discounts = 1.0 / np.log2(np.arange(2, len(g) + 2))
    dcg = float((g * discounts).sum())
    idcg = float(discounts[:ng].sum())
    return dcg / idcg if idcg > 0 else float("nan")

def cue_retrieval_metrics(instances) -> dict:
    acc = {"r_precision": [], "map": [], "mrr": [], "ndcg": []}
    for sc, gd in instances:
        for key, fn in (("r_precision", r_precision), ("map", average_precision),
                        ("mrr", reciprocal_rank), ("ndcg", ndcg)):
            v = fn(sc, gd)
            if v == v:
                acc[key].append(v)
    out = {k: (float(np.mean(v)) if v else float("nan")) for k, v in acc.items()}
    out["n"] = len(acc["map"])
    return out

def balanced_accuracy(a: np.ndarray, p: np.ndarray, K: int) -> float:
    a = np.asarray(a, int); p = np.asarray(p, int)
    recs = []
    for c in range(K):
        m = a == c
        if m.any():
            recs.append(float((p[m] == c).mean()))
    return float(np.mean(recs)) if recs else float("nan")

def off1_prf(a: np.ndarray, p: np.ndarray, K: int):
    a = np.asarray(a, int); p = np.asarray(p, int)
    precs, recs, f1s = [], [], []
    for c in range(K):
        tc = (a == c)
        if not tc.any():
            continue
        rec = float((np.abs(p[tc] - c) <= 1).mean())
        pc = (p == c)
        prec = float((np.abs(a[pc] - c) <= 1).mean()) if pc.any() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precs.append(prec); recs.append(rec); f1s.append(f1)
    if not recs:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(precs)), float(np.mean(recs)), float(np.mean(f1s))

def macro_f1(a: np.ndarray, p: np.ndarray, K: int) -> float:
    a = np.asarray(a, int); p = np.asarray(p, int)
    f1s = []
    for c in range(K):
        if not (a == c).any():
            continue
        tp = int(((p == c) & (a == c)).sum())
        fp = int(((p == c) & (a != c)).sum())
        fn = int(((p != c) & (a == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")

_SUITE_METRICS = ("acc", "bacc", "recall", "f1", "kappa", "kendall")

SUITE_KEYS = [f"{tol}_{m}" for tol in ("exact", "o1") for m in _SUITE_METRICS]

def snap_within_one(a, p) -> np.ndarray:
    a = np.asarray(a, int); p = np.asarray(p, int)
    return np.where(np.abs(p - a) <= 1, a, p)

def _score_block(a: np.ndarray, p: np.ndarray, K: int) -> dict:
    a = np.asarray(a, int); p = np.asarray(p, int)
    rec = balanced_accuracy(a, p, K)
    return {
        "acc":     float((p == a).mean()) if len(a) else float("nan"),
        "bacc":    rec,
        "recall":  rec,
        "f1":      macro_f1(a, p, K),
        "kappa":   _linear_weighted_kappa(_confusion(a, p, K), K),
        "kendall": kendall_tau_b(a, p),
    }

def ordinal_suite(a, p, K: int) -> dict:
    ex = _score_block(a, p, K)
    o1 = _score_block(a, snap_within_one(a, p), K)
    out = {f"exact_{k}": v for k, v in ex.items()}
    out.update({f"o1_{k}": v for k, v in o1.items()})
    return out
