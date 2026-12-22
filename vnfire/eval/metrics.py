"""Honest metrics on the natural (non-resampled) distribution."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def best_f1_threshold(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    order = np.argsort(-p)
    ys = y[order].astype(np.float64)
    ws = np.ones_like(ys) if w is None else w[order].astype(np.float64)
    tp = np.cumsum(ys * ws)
    fp = np.cumsum((1 - ys) * ws)
    P = (ys * ws).sum()
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / max(P, 1e-12)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    # only evaluate at distinct score boundaries
    ps = p[order]
    last = np.r_[ps[1:] != ps[:-1], True]
    i = int(np.argmax(np.where(last, f1, -1)))
    return float(ps[i])


def binary_report(y: np.ndarray, p: np.ndarray, thr: float, p_ref: np.ndarray | None = None) -> dict:
    y = y.astype(np.int8)
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    brier = float(np.mean((p - y) ** 2))
    out = {
        "n": int(len(y)),
        "base_rate": round(float(y.mean()), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 5) if 0 < y.sum() < len(y) else None,
        "roc_auc": round(float(roc_auc_score(y, p)), 5) if 0 < y.sum() < len(y) else None,
        "brier": round(brier, 6),
        # ngưỡng theo ô (v5 ngưỡng vùng) -> ghi trung vị, kèm cờ
        "threshold": round(float(np.median(thr)), 6),
        **({"threshold_per_cell": True} if np.ndim(thr) else {}),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 5),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }
    if p_ref is not None:
        b_ref = float(np.mean((p_ref - y) ** 2))
        out["brier_skill_vs_clim"] = round(1.0 - brier / max(b_ref, 1e-12), 5)
    return out


def topk_report(T: np.ndarray, y: np.ndarray, p: np.ndarray, k_cells: int) -> dict:
    """Each day alert the k highest-risk cells. Recall = share of fire cell-days inside the daily top-k."""
    order = np.lexsort((-p, T))
    Ts, ys = T[order], y[order]
    first = np.r_[True, Ts[1:] != Ts[:-1]]
    start_idx = np.maximum.accumulate(np.where(first, np.arange(len(Ts)), 0))
    rank = np.arange(len(Ts)) - start_idx
    sel = rank < k_cells
    hits = int(ys[sel].sum())
    n_pos = int(ys.sum())
    return {
        "k_cells_per_day": k_cells,
        "recall": round(hits / max(n_pos, 1), 5),
        "precision": round(hits / max(int(sel.sum()), 1), 5),
        "alerts": int(sel.sum()),
    }


def event_3x3_report(T: np.ndarray, cell: np.ndarray, y: np.ndarray, pred: np.ndarray, adj_incl_self, n_cells: int) -> dict:
    """Same-day 3x3 neighbourhood matching (no ±1 day, no 'uncertain' credit).

    recall   : fire cell-days with an alert in the 3x3 neighbourhood on the same day
    precision: alerts with a fire in the 3x3 neighbourhood on the same day
    """
    days, inv = np.unique(T, return_inverse=True)
    Y = np.zeros((len(days), n_cells), dtype=np.float32)
    P = np.zeros((len(days), n_cells), dtype=np.float32)
    Y[inv, cell] = y
    P[inv, cell] = pred
    Yd = np.asarray(adj_incl_self @ Y.T).T > 0
    Pd = np.asarray(adj_incl_self @ P.T).T > 0
    pos = Y > 0
    al = P > 0
    rec = (pos & Pd).sum() / max(pos.sum(), 1)
    prec = (al & Yd).sum() / max(al.sum(), 1)
    return {
        "recall_3x3": round(float(rec), 5),
        "precision_3x3": round(float(prec), 5),
        "f1_3x3": round(float(2 * prec * rec / max(prec + rec, 1e-12)), 5),
        "alerts_per_day": round(float(al.sum() / len(days)), 2),
    }
