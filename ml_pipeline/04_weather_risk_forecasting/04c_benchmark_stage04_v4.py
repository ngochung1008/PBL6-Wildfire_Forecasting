"""Step 4b (Stage 04 v4 — Local CPU, vectorized): 1-to-1 Benchmark vs Baseline, v2 & v3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = PROJECT_ROOT / "models" / "weather_risk_v2"
V3_DIR = PROJECT_ROOT / "models" / "weather_risk_v3"
V4_DIR = PROJECT_ROOT / "models" / "weather_risk_v4"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUT_NPZ = V4_DIR / "stage04_v4_superhybrid_preds.npz"
OUT_JSON = REPORTS_DIR / "stage04_v4_benchmark.json"
OUT_MD = REPORTS_DIR / "STAGE04_V4_BENCHMARK_REPORT.md"


def sl(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / len(y)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def opt_w(plist: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    Z = np.column_stack([sl(p) for p in plist])
    k = Z.shape[1]
    res = minimize(
        lambda w: -float(np.mean(y * np.log(np.clip(expit(Z @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))), 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(expit(Z @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))), 1e-6, 1 - 1e-6)))),
        np.full(k, 1.0 / k), method="SLSQP", bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
    )
    w = np.maximum(res.x, 0.0)
    return w / (w.sum() + 1e-12)


def opt_f1_th(yv: np.ndarray, pv: np.ndarray) -> float:
    o = np.argsort(-pv, kind="mergesort")
    ys, ps = yv[o].astype(np.float64), pv[o]
    tp = np.cumsum(ys)
    f1s = 2.0 * tp / (np.arange(1, len(ys) + 1) + max(float(ys.sum()), 1.0))
    m = (ps >= 0.08) & (ps <= 0.55)
    return round(float(ps[int(np.argmax(np.where(m, f1s, -1.0)))]), 4) if np.any(m) else 0.25


def ev(y: np.ndarray, p: np.ndarray, th: float) -> dict[str, Any]:
    yp = (p >= th).astype(np.int32)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "f1": round(float(f1_score(y, yp, zero_division=0)), 5),
        "precision": round(float(precision_score(y, yp, zero_division=0)), 5),
        "recall": round(float(recall_score(y, yp, zero_division=0)), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece": round(compute_ece(y, p), 5),
    }


def main() -> None:
    base = np.load(V2_DIR / "baseline_preds.npz", allow_pickle=True)
    v2h = np.load(V2_DIR / "stage04_v2_hybrid_preds.npz", allow_pickle=True)
    v3h = np.load(V3_DIR / "stage04_v3_superhybrid_preds.npz", allow_pickle=True)
    s3 = np.load(V3_DIR / "stgnn_v3_preds.npz", allow_pickle=True)
    s4 = np.load(V4_DIR / "stgnn_v4_preds.npz", allow_pickle=True)
    tcn = np.load(V2_DIR / "tcn_v2_reg_preds.npz", allow_pickle=True)

    eco_va = base["val_ecoregion"].astype(str)
    eco_te = base["test_ecoregion"].astype(str)
    fr_va = base["val_fire_self_3d"] == 0.0
    fr_te = base["test_fire_self_3d"] == 0.0
    dnb_te = eco_te == "dong_nam_bo"

    out_npz = {
        "val_issue_date": base["val_issue_date"].astype(str),
        "val_grid_id": base["val_grid_id"].astype(str),
        "test_issue_date": base["test_issue_date"].astype(str),
        "test_grid_id": base["test_grid_id"].astype(str),
    }
    rep: dict[str, Any] = {"horizons": {}}
    md = ["# BÁO CÁO STAGE 04 v4 (`v3 + Lunar Calendar + OSM Vietnam + WorldCover 10m Edge`)", "", "Test độc lập `2025–2026` (`N = 313,720`).", ""]

    for h in ("24h", "48h", "72h"):
        g4 = np.load(V4_DIR / f"gbdt_v4_preds_{h}.npz", allow_pickle=True)
        yv, yt = base[f"y_val_{h}"], base[f"y_test_{h}"]
        assert np.array_equal(yv, g4["y_val"]) and np.array_equal(yt, g4["y_test"])

        wg = opt_w([g4["val_lgb"], g4["val_xgb"], g4["val_cat"]], yv)
        pvg = expit(wg[0] * sl(g4["val_lgb"]) + wg[1] * sl(g4["val_xgb"]) + wg[2] * sl(g4["val_cat"]))
        ptg = expit(wg[0] * sl(g4["test_lgb"]) + wg[1] * sl(g4["test_xgb"]) + wg[2] * sl(g4["test_cat"]))

        wf = opt_w([pvg[fr_va], g4["val_fr_lgb"][fr_va], g4["val_fr_cat"][fr_va]], yv[fr_va])
        pvs, pts = pvg.copy(), ptg.copy()
        pvs[fr_va] = expit(wf[0] * sl(pvg[fr_va]) + wf[1] * sl(g4["val_fr_lgb"][fr_va]) + wf[2] * sl(g4["val_fr_cat"][fr_va]))
        pts[fr_te] = expit(wf[0] * sl(ptg[fr_te]) + wf[1] * sl(g4["test_fr_lgb"][fr_te]) + wf[2] * sl(g4["test_fr_cat"][fr_te]))

        wh = opt_w([pvs, s4[f"val_{h}"], s3[f"val_{h}"], tcn[f"val_{h}"]], yv)
        zv = wh[0] * sl(pvs) + wh[1] * sl(s4[f"val_{h}"]) + wh[2] * sl(s3[f"val_{h}"]) + wh[3] * sl(tcn[f"val_{h}"])
        zt = wh[0] * sl(pts) + wh[1] * sl(s4[f"test_{h}"]) + wh[2] * sl(s3[f"test_{h}"]) + wh[3] * sl(tcn[f"test_{h}"])

        # Per-ecoregion smooth Platt calibration
        pv_cal = np.zeros_like(pvs, dtype=np.float32)
        pt_cal = np.zeros_like(pts, dtype=np.float32)
        for eco in np.unique(eco_va):
            emv, emt = eco_va == eco, eco_te == eco
            lr = LogisticRegression(C=5.0).fit(zv[emv].reshape(-1, 1), yv[emv])
            pv_cal[emv] = lr.predict_proba(zv[emv].reshape(-1, 1))[:, 1].astype(np.float32)
            pt_cal[emt] = lr.predict_proba(zt[emt].reshape(-1, 1))[:, 1].astype(np.float32)

        out_npz[f"val_{h}"] = pv_cal
        out_npz[f"test_{h}"] = pt_cal

        md.append(f"## Horizon `{h}`")
        md.append("")
        md.append("| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v3`** | **`F1`** | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | **`ĐNB F1`** |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        v3_pr = float(average_precision_score(yt, v3h[f"test_{h}"]))
        tbl = {}
        for mn, pva, pte in [
            ("Baseline_prod", base[f"val_{h}"], base[f"test_{h}"]),
            ("Stage04_v2_Hybrid", v2h[f"val_{h}"], v2h[f"test_{h}"]),
            ("Stage04_v3_SuperHybrid", v3h[f"val_{h}"], v3h[f"test_{h}"]),
            ("GBDT_v4_plus_Fresh", pvs, pts),
            ("WildfireSTGNN_v4", s4[f"val_{h}"], s4[f"test_{h}"]),
            ("SuperHybrid_v4", pv_cal, pt_cal),
        ]:
            th = opt_f1_th(yv, pva)
            m = ev(yt, pte, th)
            mf = ev(yt[fr_te], pte[fr_te], th)
            md_nb = ev(yt[dnb_te], pte[dnb_te], th)
            tbl[mn] = {"th": th, "all": m, "fresh": mf, "dnb": md_nb}
            md.append(f"| `{mn}` | {m['roc_auc']:.5f} | **{m['pr_auc']:.5f}** | {m['pr_auc']-v3_pr:+.5f} | **{m['f1']:.5f}** | {m['ece']:.5f} | **{mf['pr_auc']:.5f}** | **{md_nb['pr_auc']:.5f}** | **{md_nb['f1']:.4f}** |")
        md.append(f"\n- Weights `[GBDTv4+Fresh, STGNNv4, STGNNv3, TCNv2]`: `{[round(float(x),3) for x in wh]}`\n")
        rep["horizons"][h] = {"weights_superhybrid": [round(float(x), 4) for x in wh], "models": tbl}

    np.savez_compressed(OUT_NPZ, **out_npz)
    OUT_JSON.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
