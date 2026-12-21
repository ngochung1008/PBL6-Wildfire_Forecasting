"""Step 3 (Stage 04 v3 — Local CPU): 1-to-1 Benchmark vs Baseline prod & Stage 04 v2 Hybrid.

Compares on untouched Test 2025-2026 (N = 313,720 natural distribution):
  - Baseline_prod
  - Stage04_v2_Hybrid (Platt)
  - GBDT_v3_Ensemble (LGB + XGB + CAT with macro-spatial burning waves)
  - GBDT_v3_plus_Specialists (Fresh Specialist LGB+CAT + shrunk Eco-Residual per ecoregion)
  - WildfireSTGNN_v3 (NEW 2D Graph + Dilated Temporal ConvNet)
  - SuperHybrid_v3 (logit blend of GBDT_v3+Specialists + STGNN_v3 + TCN_v2_reg)
    with Val 2-fold CV selection between Global Platt vs Per-Ecoregion Smooth Platt!

Outputs:
  - models/weather_risk_v3/stage04_v3_superhybrid_preds.npz
  - reports/stage04_v3_benchmark.json
  - reports/STAGE04_V3_BENCHMARK_REPORT.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = PROJECT_ROOT / "models" / "weather_risk_v2"
V3_DIR = PROJECT_ROOT / "models" / "weather_risk_v3"
REPORTS_DIR = PROJECT_ROOT / "reports"

OUT_SUPER_NPZ = V3_DIR / "stage04_v3_superhybrid_preds.npz"
OUT_JSON = REPORTS_DIR / "stage04_v3_benchmark.json"
OUT_MD = REPORTS_DIR / "STAGE04_V3_BENCHMARK_REPORT.md"


def safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(m):
            ece += (float(m.sum()) / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float | np.ndarray) -> dict[str, Any]:
    y_pred = (y_prob >= thr).astype(np.int32)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "csi": round(float(csi), 5),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
    }


def precision_frontier(y_true: np.ndarray, y_prob: np.ndarray, targets=(0.40, 0.50, 0.70, 0.75, 0.80, 0.85)) -> dict[str, Any]:
    order = np.argsort(-y_prob, kind="mergesort")
    ys = y_true[order].astype(np.float64)
    ps = y_prob[order]
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    prec = tp / n_al
    tot_pos = max(float(ys.sum()), 1.0)
    rec = tp / tot_pos
    valid = n_al >= 50
    out: dict[str, Any] = {}
    for t in targets:
        idxs = np.flatnonzero(valid & (prec >= t))
        if idxs.size == 0:
            out[f"p{int(t*100)}"] = None
        else:
            # Largest recall achieving precision >= t (scan from largest k satisfying prec >= t)
            i = int(idxs[-1])
            out[f"p{int(t*100)}"] = {"th": round(float(ps[i]), 3), "prec": round(float(prec[i]), 4), "rec": round(float(rec[i]), 4), "alerts": int(i + 1)}
    return out


def optimize_logit_weights(preds_val: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    Z = np.column_stack([safe_logit(p) for p in preds_val])
    k = Z.shape[1]

    def loss_fn(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        w = w / (w.sum() + 1e-12)
        p = np.clip(expit(Z @ w), 1e-6, 1.0 - 1e-6)
        return -float(np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))

    res = minimize(
        loss_fn, np.full(k, 1.0 / k), method="SLSQP",
        bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
    )
    w = np.maximum(res.x, 0.0)
    return w / (w.sum() + 1e-12)


def smooth_calibrate_cv(
    p_va: np.ndarray, y_va: np.ndarray, yr_va: np.ndarray, eco_va: np.ndarray,
    p_te: np.ndarray, eco_te: np.ndarray,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Compare Global Platt vs Per-Ecoregion Platt using 2-fold temporal CV (2023 <-> 2024)."""
    folds = [(yr_va == 2023, yr_va == 2024), (yr_va == 2024, yr_va == 2023)]
    z_va = safe_logit(p_va)
    z_te = safe_logit(p_te)

    # Global Platt CV
    oof_gl = np.zeros_like(p_va, dtype=np.float64)
    for tr_m, va_m in folds:
        lr = LogisticRegression(C=10.0)
        lr.fit(z_va[tr_m].reshape(-1, 1), y_va[tr_m])
        oof_gl[va_m] = lr.predict_proba(z_va[va_m].reshape(-1, 1))[:, 1]
    sc_gl = float(brier_score_loss(y_va, oof_gl)) + 0.1 * compute_ece(y_va, oof_gl)

    # Per-Ecoregion Platt CV
    oof_ec = np.zeros_like(p_va, dtype=np.float64)
    for tr_m, va_m in folds:
        for eco in np.unique(eco_va):
            et = tr_m & (eco_va == eco)
            ev = va_m & (eco_va == eco)
            if ev.sum() == 0:
                continue
            if y_va[et].sum() >= 50:
                lr = LogisticRegression(C=5.0)
                lr.fit(z_va[et].reshape(-1, 1), y_va[et])
                oof_ec[ev] = lr.predict_proba(z_va[ev].reshape(-1, 1))[:, 1]
            else:
                lr = LogisticRegression(C=10.0)
                lr.fit(z_va[tr_m].reshape(-1, 1), y_va[tr_m])
                oof_ec[ev] = lr.predict_proba(z_va[ev].reshape(-1, 1))[:, 1]
    sc_ec = float(brier_score_loss(y_va, oof_ec)) + 0.1 * compute_ece(y_va, oof_ec)

    if sc_ec < sc_gl - 1e-5:
        out_va = np.zeros_like(p_va, dtype=np.float32)
        out_te = np.zeros_like(p_te, dtype=np.float32)
        for eco in np.unique(eco_va):
            em_v = eco_va == eco
            em_t = eco_te == eco
            if y_va[em_v].sum() >= 50:
                lr = LogisticRegression(C=5.0)
                lr.fit(z_va[em_v].reshape(-1, 1), y_va[em_v])
            else:
                lr = LogisticRegression(C=10.0)
                lr.fit(z_va.reshape(-1, 1), y_va)
            out_va[em_v] = lr.predict_proba(z_va[em_v].reshape(-1, 1))[:, 1].astype(np.float32)
            out_te[em_t] = lr.predict_proba(z_te[em_t].reshape(-1, 1))[:, 1].astype(np.float32)
        return "platt_eco", out_va, out_te

    lr = LogisticRegression(C=10.0)
    lr.fit(z_va.reshape(-1, 1), y_va)
    return (
        "platt_global",
        lr.predict_proba(z_va.reshape(-1, 1))[:, 1].astype(np.float32),
        lr.predict_proba(z_te.reshape(-1, 1))[:, 1].astype(np.float32),
    )


def optimize_f1_th(y_va: np.ndarray, p_va: np.ndarray) -> float:
    order = np.argsort(-p_va, kind="mergesort")
    ys = y_va[order].astype(np.float64)
    ps = p_va[order]
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    tot = float(ys.sum())
    if tot == 0:
        return 0.25
    f1s = 2.0 * tp / (n_al + tot)
    mask = (ps >= 0.08) & (ps <= 0.55)
    if not np.any(mask):
        return 0.25
    masked_f1 = np.where(mask, f1s, -1.0)
    return round(float(ps[int(np.argmax(masked_f1))]), 4)


def main() -> None:
    base = np.load(V2_DIR / "baseline_preds.npz", allow_pickle=True)
    v2h = np.load(V2_DIR / "stage04_v2_hybrid_preds.npz", allow_pickle=True)
    tcn = np.load(V2_DIR / "tcn_v2_reg_preds.npz", allow_pickle=True)
    stgnn = np.load(V3_DIR / "stgnn_v3_preds.npz", allow_pickle=True)

    yr_va = base["val_year"]
    eco_va = base["val_ecoregion"].astype(str)
    eco_te = base["test_ecoregion"].astype(str)
    f3_va = base["val_fire_self_3d"]
    f3_te = base["test_fire_self_3d"]
    fresh_va = f3_va == 0.0
    fresh_te = f3_te == 0.0

    super_payload: dict[str, np.ndarray] = {
        "val_issue_date": base["val_issue_date"].astype(str),
        "val_grid_id": base["val_grid_id"].astype(str),
        "test_issue_date": base["test_issue_date"].astype(str),
        "test_grid_id": base["test_grid_id"].astype(str),
    }
    report: dict[str, Any] = {"horizons": {}}
    md = [
        "# BÁO CÁO ĐỐI SÁNH STAGE 04 v3 (`STGNN 2D` + `Fresh Specialist` + `Eco-Residual` + `Macro-Spatial Waves`)",
        "",
        "Chấm 1-1 trên **Test độc lập `2025–2026` (`N = 313,720`)** giữ nguyên phân phối tự nhiên.",
        "",
    ]

    for h in ("24h", "48h", "72h"):
        g3 = np.load(V3_DIR / f"gbdt_v3_preds_{h}.npz", allow_pickle=True)
        yv, yt = base[f"y_val_{h}"], base[f"y_test_{h}"]
        assert np.array_equal(yv, g3["y_val"]) and np.array_equal(yt, g3["y_test"])
        assert np.array_equal(yv, stgnn[f"y_val_{h}"]) and np.array_equal(yt, stgnn[f"y_test_{h}"])

        # 1. Global GBDT v3 blend
        wg = optimize_logit_weights([g3["val_lgb"], g3["val_xgb"], g3["val_cat"]], yv)
        z_va_g = wg[0] * safe_logit(g3["val_lgb"]) + wg[1] * safe_logit(g3["val_xgb"]) + wg[2] * safe_logit(g3["val_cat"])
        z_te_g = wg[0] * safe_logit(g3["test_lgb"]) + wg[1] * safe_logit(g3["test_xgb"]) + wg[2] * safe_logit(g3["test_cat"])
        p_va_g, p_te_g = expit(z_va_g).astype(np.float32), expit(z_te_g).astype(np.float32)

        # 2. Fresh Specialist blend on fire_self_3d == 0
        wf = optimize_logit_weights([p_va_g[fresh_va], g3["val_fr_lgb"][fresh_va], g3["val_fr_cat"][fresh_va]], yv[fresh_va])
        z_va_sp = z_va_g.copy()
        z_te_sp = z_te_g.copy()
        z_va_sp[fresh_va] = wf[0] * z_va_g[fresh_va] + wf[1] * safe_logit(g3["val_fr_lgb"][fresh_va]) + wf[2] * safe_logit(g3["val_fr_cat"][fresh_va])
        z_te_sp[fresh_te] = wf[0] * z_te_g[fresh_te] + wf[1] * safe_logit(g3["test_fr_lgb"][fresh_te]) + wf[2] * safe_logit(g3["test_fr_cat"][fresh_te])

        # Per-ecoregion shrunk Eco-Residual correction tuned strictly on Val logloss + PR-AUC
        eco_alphas: dict[str, float] = {}
        for eco in sorted(np.unique(eco_va)):
            em_v = eco_va == eco
            em_t = eco_te == eco
            best_a = 0.0
            best_ll = float(log_loss(yv[em_v], np.clip(expit(z_va_sp[em_v]), 1e-6, 1 - 1e-6)))
            best_pr = float(average_precision_score(yv[em_v], expit(z_va_sp[em_v])))
            for a in np.linspace(0.0, 0.8, 17):
                p_try = np.clip(expit(z_va_sp[em_v] + a * g3["val_dz_eco"][em_v]), 1e-6, 1 - 1e-6)
                ll_t = float(log_loss(yv[em_v], p_try))
                pr_t = float(average_precision_score(yv[em_v], p_try))
                if ll_t <= best_ll + 1e-4 and pr_t > best_pr + 1e-4:
                    best_pr = pr_t
                    best_a = float(a)
            eco_alphas[str(eco)] = round(best_a, 3)
            z_va_sp[em_v] += best_a * g3["val_dz_eco"][em_v]
            z_te_sp[em_t] += best_a * g3["test_dz_eco"][em_t]
        p_va_sp, p_te_sp = expit(z_va_sp).astype(np.float32), expit(z_te_sp).astype(np.float32)

        # 3. SuperHybrid v3: logit blend [GBDT_v3+Spec, STGNN_v3, TCN_v2_reg]
        w_sh = optimize_logit_weights([p_va_sp, stgnn[f"val_{h}"], tcn[f"val_{h}"]], yv)
        z_va_sh = w_sh[0] * safe_logit(p_va_sp) + w_sh[1] * safe_logit(stgnn[f"val_{h}"]) + w_sh[2] * safe_logit(tcn[f"val_{h}"])
        z_te_sh = w_sh[0] * safe_logit(p_te_sp) + w_sh[1] * safe_logit(stgnn[f"test_{h}"]) + w_sh[2] * safe_logit(tcn[f"test_{h}"])
        cal_kind, p_va_sh, p_te_sh = smooth_calibrate_cv(expit(z_va_sh), yv, yr_va, eco_va, expit(z_te_sh), eco_te)

        super_payload[f"val_{h}"] = p_va_sh
        super_payload[f"test_{h}"] = p_te_sh

        candidates = [
            ("Baseline_prod", base[f"val_{h}"], base[f"test_{h}"]),
            ("Stage04_v2_Hybrid", v2h[f"val_{h}"], v2h[f"test_{h}"]),
            ("GBDT_v3_Ensemble", p_va_g, p_te_g),
            ("GBDT_v3_plus_Spec", p_va_sp, p_te_sp),
            ("WildfireSTGNN_v3", stgnn[f"val_{h}"], stgnn[f"test_{h}"]),
            ("SuperHybrid_v3", p_va_sh, p_te_sh),
        ]
        md.append(f"## Horizon `{h}` — Tổng quan Test `2025–2026` (`cal={cal_kind}`)")
        md.append("")
        md.append("| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v2`** | **`F1`** | `Prec` | `Recall` | `Brier` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        v2_pr = float(average_precision_score(yt, v2h[f"test_{h}"]))
        dnb_te = eco_te == "dong_nam_bo"
        tbl: dict[str, Any] = {}
        for mn, pva, pte in candidates:
            th = optimize_f1_th(yv, pva)
            m = eval_metrics(yt, pte, th)
            fr_pr = float(average_precision_score(yt[fresh_te], pte[fresh_te]))
            dnb_pr = float(average_precision_score(yt[dnb_te], pte[dnb_te]))
            fr_m = eval_metrics(yt[fresh_te], pte[fresh_te], th)
            dnb_m = eval_metrics(yt[dnb_te], pte[dnb_te], th)
            tbl[mn] = {
                "th": th, "metrics": m,
                "fresh": fr_m, "dong_nam_bo": dnb_m,
                "delta_vs_v2_pr": round(m["pr_auc"] - v2_pr, 5),
                "precision_frontier": precision_frontier(yt, pte, targets=(0.70, 0.75, 0.80, 0.85)),
                "fresh_frontier": precision_frontier(yt[fresh_te], pte[fresh_te], targets=(0.30, 0.40, 0.50)),
            }
            md.append(
                f"| `{mn}` | {m['roc_auc']:.5f} | **{m['pr_auc']:.5f}** | {m['pr_auc']-v2_pr:+.5f} | "
                f"**{m['f1']:.5f}** | {m['precision']:.4f} | {m['recall']:.4f} | {m['brier']:.5f} | {m['ece']:.5f} | "
                f"**{fr_pr:.5f}** | **{dnb_pr:.5f}** |"
            )

        md.extend([
            "",
            f"- Weights: GBDT `[LGB,XGB,CAT]`=`{[round(float(x),3) for x in wg]}` | Fresh `[GBDT,LGBf,CATf]`=`{[round(float(x),3) for x in wf]}` | SuperHybrid `[GBDT+Spec,STGNN,TCN]`=`{[round(float(x),3) for x in w_sh]}` | EcoAlphas=`{eco_alphas}`",
            "",
            f"### Horizon `{h}` — High-Precision Tail (`Recall @ Prec >= 75% / 80% / 85%`) & Fresh",
            "",
            "| Mô hình | `Rec@P75` | `Rec@P80` | `Rec@P85` | `Fresh Rec@P40` | `Fresh Rec@P50` |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for mn in ("Baseline_prod", "Stage04_v2_Hybrid", "WildfireSTGNN_v3", "SuperHybrid_v3"):
            pf = tbl[mn]["precision_frontier"]
            ff = tbl[mn]["fresh_frontier"]
            fmt = lambda d: f"{d['rec']*100:.1f}%" if d else "—"
            md.append(f"| `{mn}` | {fmt(pf['p75'])} | {fmt(pf['p80'])} | {fmt(pf['p85'])} | {fmt(ff['p40'])} | {fmt(ff['p50'])} |")
        md.append("")

        # Ecoregions comparison v2 vs v3
        eco_tbl: dict[str, Any] = {}
        md.append(f"### Horizon `{h}` — 6 Vùng sinh thái (`v2` vs `SuperHybrid_v3`)")
        md.append("")
        md.append("| Vùng | `v2 PR-AUC` | **`v3 PR-AUC`** | **`Δ PR-AUC`** | `v2 F1` | **`v3 F1`** |")
        md.append("|---|---:|---:|---:|---:|---:|")
        th_v2 = tbl["Stage04_v2_Hybrid"]["th"]
        th_v3 = tbl["SuperHybrid_v3"]["th"]
        for eco in sorted(np.unique(eco_te)):
            em = eco_te == eco
            m2 = eval_metrics(yt[em], v2h[f"test_{h}"][em], th_v2)
            m3 = eval_metrics(yt[em], p_te_sh[em], th_v3)
            eco_tbl[str(eco)] = {"v2": m2, "v3": m3}
            md.append(f"| `{eco}` | {m2['pr_auc']:.5f} | **{m3['pr_auc']:.5f}** | {m3['pr_auc']-m2['pr_auc']:+.5f} | {m2['f1']:.4f} | **{m3['f1']:.4f}** |")
        md.append("")

        jb = joblib.load(V3_DIR / f"gbdt_v3_{h}.joblib") if (V3_DIR / f"gbdt_v3_{h}.joblib").exists() else {}
        report["horizons"][h] = {
            "calibrator": cal_kind,
            "weights_gbdt": [round(float(x), 4) for x in wg],
            "weights_fresh": [round(float(x), 4) for x in wf],
            "weights_superhybrid": [round(float(x), 4) for x in w_sh],
            "eco_alphas": eco_alphas,
            "models": tbl,
            "ecoregions": eco_tbl,
            "top_features": jb.get("top_features", [])[:20],
        }

    np.savez_compressed(OUT_SUPER_NPZ, **super_payload)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Benchmark v3] Saved {OUT_SUPER_NPZ}, {OUT_MD}, {OUT_JSON}")
    print("\n".join(md[:55]))


if __name__ == "__main__":
    main()
