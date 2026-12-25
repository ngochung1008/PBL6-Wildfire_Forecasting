"""Stage 05 v6 — Shared evaluation library & temporal-CV protocol (Phase 0).

Single source of truth for every v6 experiment so that numbers are comparable 1-1:

  * Split / fold definitions (strict temporal, no random split, test untouched until the end).
  * Metric definitions IDENTICAL to v4.5 / v5 / v5.6 (`eval_counts`, `opt_f1_th`, ECE 15 bins,
    `tp_at_fp` == `v5f.eval_at_fixed_fp`) so legacy numbers reproduce exactly.
  * Operating-point helpers: TP at a fixed FP budget, FP at a fixed TP target, threshold
    from a per-day FP budget chosen on validation.
  * Segment breakdown (persistent / fresh / ecoregion / Đông Nam Bộ).
  * Day-block bootstrap (resampling whole issue days, preserving spatial correlation inside a
    day) for confidence intervals of PR-AUC and TP@FP, including PAIRED deltas between models.

Pure numpy / pandas / sklearn: CPU only, no heavy imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HORIZONS: tuple[str, ...] = ("24h", "48h", "72h")
ECOREGIONS: tuple[str, ...] = ("tay_bac", "dong_bac", "bac_trung_bo", "tay_nguyen", "dong_nam_bo", "other")


# =============================================================================
# 1. Temporal protocol
# =============================================================================
@dataclass(frozen=True)
class Fold:
    name: str
    train: tuple[str, str]
    val: tuple[str, str]


# Every v6 design decision (features, hyper-params, weights, calibration, thresholds) is taken on
# these two forward-chaining folds ONLY. Each validation year contains one full dry season.
CV_FOLDS: tuple[Fold, ...] = (
    Fold("A", train=("2022-07-01", "2023-06-30"), val=("2023-07-01", "2024-06-30")),
    Fold("B", train=("2022-07-01", "2024-06-30"), val=("2024-07-01", "2025-06-30")),
)
# Legacy split used by v2 → v5.6 (== fold B). Kept to reproduce historical numbers.
LEGACY_TRAIN = ("2022-07-01", "2024-06-30")
LEGACY_VAL = ("2024-07-01", "2025-06-30")
# Final refit window for the candidate that is scored once on test.
FINAL_FIT = ("2022-07-01", "2025-06-30")
TEST = ("2025-07-01", "2026-11-13")
UNION_TEST = ("2025-07-01", "2026-10-31")  # MCD64A1 C6.1 coverage end

# Reference operating points (FIRMS test, N=230,460, 501 days).
TEST_DAYS_REF = 501
# M1_v5 / M1_v56_CleanBase at its Val-F1 (WATCH) threshold.
FP_REF_M1: dict[str, int] = {"24h": 9251, "48h": 15118, "72h": 17366}
TP_REF_M1: dict[str, int] = {"24h": 6573, "48h": 12582, "72h": 17017}
# v4.5 fixed-FP convention used by all historical reports.
FP_REF_V45: dict[str, int] = {"24h": 9230, "48h": 14332, "72h": 17721}


def date_mask(dates: np.ndarray | pd.Series, start: str, end: str) -> np.ndarray:
    d = np.asarray(dates).astype(str)
    return (d >= start) & (d <= end)


def forest_gate(df: pd.DataFrame) -> np.ndarray:
    """Forest eligibility gate used by every Stage 05 model since v4 (non-gated rows get p=0)."""
    return (df["forest_prob"].to_numpy() >= 0.15) & df["is_forest_eligible"].to_numpy(dtype=bool)


# =============================================================================
# 2. Metrics (bit-identical to v4.5 definitions)
# =============================================================================
def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / len(y)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def opt_f1_th(yv: np.ndarray, pv: np.ndarray) -> float:
    o = np.argsort(-pv, kind="mergesort")
    ys, ps = yv[o].astype(np.float64), pv[o]
    tp = np.cumsum(ys)
    f1s = 2.0 * tp / (np.arange(1, len(ys) + 1) + max(float(ys.sum()), 1.0))
    m = (ps >= 0.08) & (ps <= 0.60)
    return round(float(ps[int(np.argmax(np.where(m, f1s, -1.0)))]), 4) if np.any(m) else 0.25


def find_tier_th(yv: np.ndarray, pv: np.ndarray, val_days: int, min_prec: float,
                 max_ad: float | None = None, floor_th: float = 0.0) -> float:
    o = np.argsort(-pv, kind="mergesort")
    ys, ps = yv[o].astype(np.float64), pv[o]
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    c = (n_al >= 30) & (tp / n_al >= min_prec) & (ps >= floor_th)
    if max_ad is not None:
        c &= (n_al / max(val_days, 1) <= max_ad)
    ix = np.flatnonzero(c)
    return round(float(ps[int(ix[-1])]), 4) if ix.size > 0 else round(max(0.90, floor_th), 4)


def rec_at_prec(y: np.ndarray, p: np.ndarray, target_p: float) -> float | None:
    o = np.argsort(-p, kind="mergesort")
    ys = y[o].astype(np.float64)
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    ix = np.flatnonzero((n_al >= 40) & (tp / n_al >= target_p))
    return round(float(tp[int(ix[-1])] / max(float(ys.sum()), 1.0)), 4) if ix.size > 0 else None


def eval_counts(y: np.ndarray, p: np.ndarray, th: float, days: int) -> dict[str, Any]:
    y = np.asarray(y).astype(np.int32)
    p = np.asarray(p, dtype=np.float64)
    yp = (p >= th).astype(np.int32)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    tot = tp + fp
    prec = tp / tot if tot else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    has_both = 0 < int(y.sum()) < len(y)
    return {
        "th": round(float(th), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 5) if has_both else None,
        "pr_auc": round(float(average_precision_score(y, p)), 5) if has_both else None,
        "f1": round(float(f1), 5),
        "precision": round(float(prec), 4),
        "fdr": round(float(1.0 - prec), 4),
        "recall": round(float(rec), 4),
        "fnr": round(float(1.0 - rec), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece": round(compute_ece(y, p), 5),
        "rec_p75": rec_at_prec(y, p, 0.75),
        "rec_p80": rec_at_prec(y, p, 0.80),
        "alerts": tot,
        "alerts_per_day": round(tot / max(days, 1), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# =============================================================================
# 3. Operating points
# =============================================================================
def tp_at_fp(y: np.ndarray, p: np.ndarray, target_fp: int) -> dict[str, Any]:
    """Highest-ranked alert set with FP <= target_fp (identical to v5f.eval_at_fixed_fp)."""
    o = np.argsort(-p, kind="mergesort")
    ys = np.asarray(y)[o].astype(np.int64)
    fps = np.cumsum(1 - ys)
    tps = np.cumsum(ys)
    ix = np.flatnonzero(fps <= target_fp)
    if ix.size == 0:
        return {"tp": 0, "fp": 0, "fn": int(ys.sum()), "alerts": 0, "prec": 0.0, "rec": 0.0, "th": 1.0}
    k = int(ix[-1])
    tp, fp = int(tps[k]), int(fps[k])
    fn = int(ys.sum()) - tp
    tot = tp + fp
    return {
        "tp": tp, "fp": fp, "fn": fn, "alerts": tot,
        "prec": round(tp / max(tot, 1) * 100.0, 2),
        "rec": round(tp / max(tp + fn, 1) * 100.0, 2),
        "th": round(float(np.asarray(p)[o[k]]), 5),
    }


def fp_at_tp(y: np.ndarray, p: np.ndarray, target_tp: int) -> dict[str, Any]:
    """Smallest alert set reaching TP >= target_tp: how many false alarms does that cost?"""
    o = np.argsort(-p, kind="mergesort")
    ys = np.asarray(y)[o].astype(np.int64)
    tps = np.cumsum(ys)
    ix = np.flatnonzero(tps >= target_tp)
    if ix.size == 0:
        return {"tp": int(tps[-1]), "fp": int(len(ys) - tps[-1]), "reached": False, "th": 0.0}
    k = int(ix[0])
    tp = int(tps[k])
    fp = int(k + 1 - tp)
    return {"tp": tp, "fp": fp, "reached": True, "prec": round(tp / max(k + 1, 1) * 100.0, 2),
            "th": round(float(np.asarray(p)[o[k]]), 5)}


def th_for_fp_per_day(y_val: np.ndarray, p_val: np.ndarray, val_days: int, fp_per_day: float) -> float:
    """Threshold whose Val false-alarm rate equals the requested per-day FP budget."""
    r = tp_at_fp(y_val, p_val, int(round(fp_per_day * val_days)))
    return float(r["th"])


# =============================================================================
# 4. Segments
# =============================================================================
def segment_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    fresh = df["is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    eco = df["ecoregion"].astype(str).to_numpy()
    seg = {"all": np.ones(len(df), dtype=bool), "persistent": ~fresh, "fresh": fresh}
    for e in ECOREGIONS:
        seg[f"eco_{e}"] = eco == e
    return seg


def evaluate(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, th: float, days: int,
             fp_budget: int | None = None, segments: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Full metric block per segment; optionally TP at the global FP budget (ranking within ALL)."""
    out: dict[str, Any] = {}
    segs = segment_masks(df)
    for name, m in segs.items():
        if segments is not None and name not in segments:
            continue
        if m.sum() == 0 or y[m].sum() == 0:
            continue
        out[name] = eval_counts(y[m], p[m], th, days)
    if fp_budget is not None:
        r = tp_at_fp(y, p, fp_budget)
        al = p >= r["th"]
        r["by_segment"] = {
            name: {"tp": int((al & m & (y == 1)).sum()), "fp": int((al & m & (y == 0)).sum()), "fn": int((~al & m & (y == 1)).sum())}
            for name, m in segs.items() if (segments is None or name in segments)
        }
        out["at_fp_budget"] = r
    return out


# =============================================================================
# 5. Day-block bootstrap
# =============================================================================
def _day_index(dates: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(np.asarray(dates).astype(str), return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv)
    return np.split(order, np.cumsum(counts)[:-1])


def _tp_at_fp_fast(ys_sorted: np.ndarray, target_fp: int) -> int:
    fps = np.cumsum(1 - ys_sorted)
    ix = np.searchsorted(fps, target_fp, side="right") - 1
    return int(np.cumsum(ys_sorted)[ix]) if ix >= 0 else 0


def bootstrap_compare(dates: np.ndarray, y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray | None = None,
                      fp_per_day: float | None = None, n_boot: int = 300, seed: int = 2026,
                      alpha: float = 0.05) -> dict[str, Any]:
    """Day-block bootstrap CIs for PR-AUC and TP@FP-budget of model A (and paired Δ = B − A).

    The FP budget scales with the number of days drawn (`fp_per_day * n_days`), so the operating
    point stays comparable across replicates.
    """
    rng = np.random.default_rng(seed)
    blocks = _day_index(dates)
    n_days = len(blocks)
    y = np.asarray(y).astype(np.int8)
    stats: dict[str, list[float]] = {"pr_a": [], "tp_a": [], "pr_b": [], "tp_b": [], "d_pr": [], "d_tp": []}
    for _ in range(n_boot):
        pick = rng.integers(0, n_days, size=n_days)
        ix = np.concatenate([blocks[i] for i in pick])
        yy = y[ix]
        if yy.sum() == 0:
            continue
        pa = p_a[ix]
        pr_a = float(average_precision_score(yy, pa))
        stats["pr_a"].append(pr_a)
        budget = int(round(fp_per_day * n_days)) if fp_per_day is not None else None
        if budget is not None:
            tp_a = _tp_at_fp_fast(yy[np.argsort(-pa, kind="mergesort")], budget)
            stats["tp_a"].append(tp_a)
        if p_b is not None:
            pb = p_b[ix]
            pr_b = float(average_precision_score(yy, pb))
            stats["pr_b"].append(pr_b)
            stats["d_pr"].append(pr_b - pr_a)
            if budget is not None:
                tp_b = _tp_at_fp_fast(yy[np.argsort(-pb, kind="mergesort")], budget)
                stats["tp_b"].append(tp_b)
                stats["d_tp"].append(tp_b - tp_a)

    def _ci(v: list[float]) -> dict[str, float] | None:
        if not v:
            return None
        a = np.asarray(v, dtype=np.float64)
        lo, hi = np.quantile(a, [alpha / 2, 1 - alpha / 2])
        return {"mean": round(float(a.mean()), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5),
                "p_le_0": round(float((a <= 0).mean()), 4)}

    return {"n_boot": n_boot, "n_days": n_days, "fp_per_day": fp_per_day,
            **{k: _ci(v) for k, v in stats.items()}}


# =============================================================================
# 6. Label helpers on the dense (n_days x n_grids) layout
# =============================================================================
def to_dense(df: pd.DataFrame, col: str, n_g: int) -> np.ndarray:
    """Requires df sorted by (issue_date, grid_id) with a complete n_days x n_grids lattice."""
    v = df[col].to_numpy()
    assert len(v) % n_g == 0, "DataFrame is not a complete day x grid lattice"
    return v.reshape(len(v) // n_g, n_g)


def shift_days(a: np.ndarray, k: int, fill: float = 0) -> np.ndarray:
    """out[d] = a[d + k] (k>0 looks forward in time), filled at the edges."""
    out = np.full_like(a, fill)
    if k > 0:
        out[:-k] = a[k:]
    elif k < 0:
        out[-k:] = a[:k]
    else:
        out = a.copy()
    return out


def neighbor_max(a: np.ndarray, adj: np.ndarray, include_self: bool = False) -> np.ndarray:
    """Max over the 3x3 neighbourhood. `adj` is the (n_g x n_g) 0/1 adjacency from v45.build_adj_3x3."""
    A = adj.astype(np.float32).copy()
    if not include_self:
        np.fill_diagonal(A, 0.0)
    return ((a.astype(np.float32) @ A.T) > 0).astype(np.int8)
