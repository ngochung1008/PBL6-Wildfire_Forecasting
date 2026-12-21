"""Step 4 (Stage 04 v2 — CPU Local): Cross-Fitted Calibration, Logit-Space Ensemble & 1-to-1 Benchmark Report.

Strictly evaluates ALL models untouched on Test 2025-2026 (N = 313,720 natural distribution):
  - Baseline prod (78 features, subsampled Train)
  - LightGBM v2 (full Train + clean v2 features)
  - XGBoost v2 (full Train + clean v2 features)
  - CatBoost v2 (full Train + clean v2 features)
  - GBDT-v2 Ensemble (+ optional LGBM-Ignition blend)
  - PyTorch Spatio-Temporal TCN v2 (if `tcn_v2_preds.npz` exists)
  - Hybrid Ensemble (GBDT-v2 + TCN v2)

Outputs:
  - reports/stage04_v2_benchmark.json
  - reports/STAGE04_V2_BENCHMARK_REPORT.md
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
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_V2_DIR = PROJECT_ROOT / "models" / "weather_risk_v2"
REPORTS_DIR = PROJECT_ROOT / "reports"

BASELINE_NPZ = MODEL_V2_DIR / "baseline_preds.npz"
TCN_INIT_NPZ = MODEL_V2_DIR / "tcn_v2_preds.npz"
TCN_REG_NPZ = MODEL_V2_DIR / "tcn_v2_reg_preds.npz"
TCN_NPZ = TCN_REG_NPZ if TCN_REG_NPZ.exists() else TCN_INIT_NPZ

OUT_JSON = REPORTS_DIR / "stage04_v2_benchmark.json"
OUT_MD = REPORTS_DIR / "STAGE04_V2_BENCHMARK_REPORT.md"
OUT_HYBRID_NPZ = MODEL_V2_DIR / "stage04_v2_hybrid_preds.npz"
OUT_HYBRID_META = MODEL_V2_DIR / "stage04_v2_hybrid_meta.json"


def safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(p.astype(np.float64), eps, 1.0 - eps))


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
        "cm": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def optimize_global_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_th, best_f1 = 0.25, -1.0
    for th in np.linspace(0.08, 0.55, 95):
        f1 = f1_score(y_val, (p_val >= th).astype(np.int32), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return round(best_th, 4)


def optimize_ecoregion_thresholds(
    eco_val: np.ndarray, y_val: np.ndarray, p_val: np.ndarray, global_th: float
) -> dict[str, float]:
    eco_ths: dict[str, float] = {}
    for eco in sorted(np.unique(eco_val)):
        m = eco_val == eco
        ye, pe = y_val[m], p_val[m]
        if ye.sum() < 50:
            eco_ths[str(eco)] = global_th
            continue
        best_th = global_th
        best_f1 = f1_score(ye, (pe >= global_th).astype(np.int32), zero_division=0)
        for th in np.linspace(max(0.08, global_th - 0.12), min(0.60, global_th + 0.12), 49):
            f1 = f1_score(ye, (pe >= th).astype(np.int32), zero_division=0)
            if f1 > best_f1 + 1e-3:
                best_f1 = f1
                best_th = float(th)
        # 50% shrinkage toward global_th to guard against Val noise
        eco_ths[str(eco)] = round(0.5 * best_th + 0.5 * global_th, 4)
    return eco_ths


def optimize_logit_weights(preds_val: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Optimize simplex weights in logit space maximizing Val logloss (smooth, strongly convex proxy for PR-AUC/Brier)."""
    Z = np.column_stack([safe_logit(p) for p in preds_val])
    k = Z.shape[1]

    def loss_fn(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        w = w / (w.sum() + 1e-12)
        p = np.clip(expit(Z @ w), 1e-6, 1.0 - 1e-6)
        return -float(np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))

    init = np.full(k, 1.0 / k)
    bounds = [(0.0, 1.0)] * k
    cons = {"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}
    res = minimize(loss_fn, init, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.maximum(res.x, 0.0)
    return w / (w.sum() + 1e-12)


def cross_fitted_calibrate(
    p_val: np.ndarray, y_val: np.ndarray, val_year: np.ndarray, p_test: np.ndarray
) -> tuple[str, np.ndarray, np.ndarray, dict[str, float]]:
    """Compare Raw vs smooth Platt (logit) using 2-fold temporal CV on Val (2023 <-> 2024).

    Strictly monotonic calibrators only (no piecewise-constant Isotonic ties that hurt PR-AUC/ECE).
    """
    folds = [(val_year == 2023, val_year == 2024), (val_year == 2024, val_year == 2023)]

    def oof_eval(kind: str) -> tuple[float, float]:
        oof = np.zeros_like(p_val, dtype=np.float64)
        for tr_m, va_m in folds:
            if kind == "raw":
                oof[va_m] = p_val[va_m]
            elif kind == "platt":
                lr = LogisticRegression(C=10.0)
                lr.fit(safe_logit(p_val[tr_m]).reshape(-1, 1), y_val[tr_m])
                oof[va_m] = lr.predict_proba(safe_logit(p_val[va_m]).reshape(-1, 1))[:, 1]
        return float(brier_score_loss(y_val, oof)), compute_ece(y_val, oof)

    cv_scores = {}
    for kind in ("raw", "platt"):
        b, e = oof_eval(kind)
        cv_scores[kind] = b + 0.1 * e

    best_kind = min(cv_scores, key=cv_scores.get)
    if best_kind == "raw":
        return best_kind, p_val.copy().astype(np.float32), p_test.copy().astype(np.float32), {k: round(v, 6) for k, v in cv_scores.items()}
    lr = LogisticRegression(C=10.0)
    lr.fit(safe_logit(p_val).reshape(-1, 1), y_val)
    return (
        best_kind,
        lr.predict_proba(safe_logit(p_val).reshape(-1, 1))[:, 1].astype(np.float32),
        lr.predict_proba(safe_logit(p_test).reshape(-1, 1))[:, 1].astype(np.float32),
        {k: round(v, 6) for k, v in cv_scores.items()},
    )


def topk_daily_recall(issue_dates: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray, ks=(10, 20, 30)) -> dict[str, float]:
    df = pd.DataFrame({"d": issue_dates, "y": y_true, "p": y_prob})
    total_pos = int(df["y"].sum())
    if total_pos == 0:
        return {f"top_{k}": 0.0 for k in ks}
    df = df.sort_values(["d", "p"], ascending=[True, False])
    df["rk"] = df.groupby("d").cumcount() + 1
    return {f"top_{k}": round(float(df.loc[df["rk"] <= k, "y"].sum() / total_pos), 5) for k in ks}


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    base = np.load(BASELINE_NPZ, allow_pickle=True)
    has_tcn = TCN_NPZ.exists()
    tcn = np.load(TCN_NPZ, allow_pickle=True) if has_tcn else None
    tcn_label = "PyTorch_TCN_v2_reg" if TCN_NPZ == TCN_REG_NPZ else "PyTorch_TCN_v2"
    has_tcn_init = TCN_REG_NPZ.exists() and TCN_INIT_NPZ.exists()
    tcn_init = np.load(TCN_INIT_NPZ, allow_pickle=True) if has_tcn_init else None

    val_year = base["val_year"]
    eco_val = base["val_ecoregion"].astype(str)
    eco_test = base["test_ecoregion"].astype(str)
    val_dates = base["val_issue_date"].astype(str)
    val_gids = base["val_grid_id"].astype(str)
    test_dates = base["test_issue_date"].astype(str)
    test_gids = base["test_grid_id"].astype(str)
    test_f1 = base["test_fire_self_1d"]
    test_f3 = base["test_fire_self_3d"]
    val_f3 = base["val_fire_self_3d"]

    hybrid_npz_payload: dict[str, np.ndarray] = {
        "val_issue_date": val_dates,
        "val_grid_id": val_gids,
        "test_issue_date": test_dates,
        "test_grid_id": test_gids,
    }
    hybrid_meta: dict[str, Any] = {
        "calibration_policy": "smooth_monotonic_only (raw_vs_platt_2fold_cv)",
        "tcn_source": TCN_NPZ.name if has_tcn else None,
        "horizons": {},
    }

    results: dict[str, Any] = {"has_tcn": bool(has_tcn), "calibration_policy": "raw_vs_platt", "horizons": {}}
    md_lines = [
        "# BÁO CÁO ĐỐI SÁNH BENCHMARK STAGE 04 v2 (Test Độc lập `2025–2026`, `N = 313,720`)",
        "",
        "Tất cả mô hình được chấm **1-1 trên cùng thứ tự hàng `(issue_date, grid_id)`** và phân phối tự nhiên (không undersample Test).",
        "",
    ]

    for h in ("24h", "48h", "72h"):
        gbdt_path = MODEL_V2_DIR / f"gbdt_v2_preds_{h}.npz"
        if not gbdt_path.exists():
            print(f"[Skip] Missing {gbdt_path}")
            continue
        g = np.load(gbdt_path, allow_pickle=True)
        yv, yt = base[f"y_val_{h}"], base[f"y_test_{h}"]
        assert np.array_equal(yv, g["y_val"]) and np.array_equal(yt, g["y_test"]), f"GBDT target mismatch on {h}"
        if has_tcn:
            assert np.array_equal(yv, tcn[f"y_val_{h}"]) and np.array_equal(yt, tcn[f"y_test_{h}"]), f"TCN target mismatch on {h}"

        p_base_va, p_base_te = base[f"val_{h}"], base[f"test_{h}"]
        th_base = optimize_global_f1_threshold(yv, p_base_va)

        models_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "Baseline_prod": (p_base_va, p_base_te),
            "LGBM_v2": (g["val_lgb"], g["test_lgb"]),
            "XGB_v2": (g["val_xgb"], g["test_xgb"]),
        }
        has_cat = bool(g["val_cat"].sum() > 0)
        if has_cat:
            models_raw["CatBoost_v2"] = (g["val_cat"], g["test_cat"])

        # GBDT-v2 Ensemble (logit space)
        g_names = ["LGBM_v2", "XGB_v2"] + (["CatBoost_v2"] if has_cat else [])
        w_gbdt = optimize_logit_weights([models_raw[n][0] for n in g_names], yv)
        z_va_g = sum(w * safe_logit(models_raw[n][0]) for w, n in zip(w_gbdt, g_names))
        z_te_g = sum(w * safe_logit(models_raw[n][1]) for w, n in zip(w_gbdt, g_names))
        models_raw["GBDT_v2_Ensemble"] = (expit(z_va_g).astype(np.float32), expit(z_te_g).astype(np.float32))

        # GBDT-v2 + LGB-Ignition gated blend (only on fresh regime fire_self_3d == 0)
        val_fresh_m = val_f3 == 0.0
        test_fresh_m = test_f3 == 0.0
        w_ign = optimize_logit_weights([models_raw["GBDT_v2_Ensemble"][0][val_fresh_m], g["val_lgb_ign"][val_fresh_m]], yv[val_fresh_m])
        p_va_ign = models_raw["GBDT_v2_Ensemble"][0].copy()
        p_te_ign = models_raw["GBDT_v2_Ensemble"][1].copy()
        p_va_ign[val_fresh_m] = expit(
            w_ign[0] * safe_logit(p_va_ign[val_fresh_m]) + w_ign[1] * safe_logit(g["val_lgb_ign"][val_fresh_m])
        )
        p_te_ign[test_fresh_m] = expit(
            w_ign[0] * safe_logit(p_te_ign[test_fresh_m]) + w_ign[1] * safe_logit(g["test_lgb_ign"][test_fresh_m])
        )
        models_raw["GBDT_v2_plus_Ign"] = (p_va_ign.astype(np.float32), p_te_ign.astype(np.float32))

        if has_tcn_init:
            models_raw["PyTorch_TCN_v2_init"] = (tcn_init[f"val_{h}"], tcn_init[f"test_{h}"])
        if has_tcn:
            models_raw[tcn_label] = (tcn[f"val_{h}"], tcn[f"test_{h}"])
            h_names = ["GBDT_v2_plus_Ign", tcn_label]
            w_hyb = optimize_logit_weights([models_raw[n][0] for n in h_names], yv)
            z_va_h = sum(w * safe_logit(models_raw[n][0]) for w, n in zip(w_hyb, h_names))
            z_te_h = sum(w * safe_logit(models_raw[n][1]) for w, n in zip(w_hyb, h_names))
            models_raw["Hybrid_GBDT_TCN_v2"] = (expit(z_va_h).astype(np.float32), expit(z_te_h).astype(np.float32))
        else:
            w_hyb = None

        # Cross-fitted calibration + metrics
        horizon_table: dict[str, Any] = {}
        best_key = "Hybrid_GBDT_TCN_v2" if has_tcn else "GBDT_v2_plus_Ign"

        md_lines.append(f"## Horizon `{h}` — Tổng quan Test `2025–2026`")
        md_lines.append("")
        md_lines.append("| Mô hình | Calib (CV) | `ROC-AUC` | **`PR-AUC`** | **`Δ PR-AUC`** | **`F1`** | `Prec` | `Recall` | `CSI` | `Brier` | `ECE` | `Top-20` |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        base_pr = float(average_precision_score(yt, p_base_te))
        best_cal_va = None
        best_cal_te = None
        best_global_th = 0.25
        best_eco_ths: dict[str, float] = {}

        for mname, (pva, pte) in models_raw.items():
            if mname == "Baseline_prod":
                cal_kind, cv_sc, cal_va, cal_te = "prod_iso", {}, pva, pte
            else:
                cal_kind, cal_va, cal_te, cv_sc = cross_fitted_calibrate(pva, yv, val_year, pte)

            th = optimize_global_f1_threshold(yv, cal_va)
            m = eval_metrics(yt, cal_te, th)
            tk = topk_daily_recall(test_dates, yt, cal_te)
            d_pr = round(m["pr_auc"] - base_pr, 5)
            horizon_table[mname] = {
                "calibrator": cal_kind,
                "cv_scores": cv_sc,
                "threshold": th,
                "metrics": m,
                "topk_recall": tk,
                "delta_pr_auc_vs_baseline": d_pr,
            }
            if mname == best_key:
                best_cal_va, best_cal_te, best_global_th = cal_va, cal_te, th
                best_eco_ths = optimize_ecoregion_thresholds(eco_val, yv, cal_va, th)
                th_eco_arr = np.array([best_eco_ths[e] for e in eco_test], dtype=np.float32)
                m_eco = eval_metrics(yt, cal_te, th_eco_arr)
                horizon_table[f"{mname}_EcoTh"] = {
                    "ecoregion_thresholds": best_eco_ths,
                    "metrics": m_eco,
                    "topk_recall": tk,
                    "delta_pr_auc_vs_baseline": d_pr,
                }
            md_lines.append(
                f"| `{mname}` | {cal_kind} | {m['roc_auc']:.5f} | **{m['pr_auc']:.5f}** | "
                f"{d_pr:+.5f} | **{m['f1']:.5f}** | {m['precision']:.4f} | {m['recall']:.4f} | "
                f"{m['csi']:.4f} | {m['brier']:.5f} | {m['ece']:.5f} | {tk['top_20']:.4f} |"
            )

        if f"{best_key}_EcoTh" in horizon_table:
            me = horizon_table[f"{best_key}_EcoTh"]["metrics"]
            tkm = horizon_table[f"{best_key}_EcoTh"]["topk_recall"]
            md_lines.append(
                f"| `{best_key}_EcoTh` | (eco th) | {me['roc_auc']:.5f} | **{me['pr_auc']:.5f}** | "
                f"{me['pr_auc']-base_pr:+.5f} | **{me['f1']:.5f}** | {me['precision']:.4f} | {me['recall']:.4f} | "
                f"{me['csi']:.4f} | {me['brier']:.5f} | {me['ece']:.5f} | {tkm['top_20']:.4f} |"
            )

        md_lines.append("")
        md_lines.append(
            f"- Weights GBDT (`{g_names}`): `{[round(float(x), 4) for x in w_gbdt]}` | "
            f"Ignition blend (`[GBDT, LGB-IGN]` on fresh): `{[round(float(x), 4) for x in w_ign]}`"
            + (f" | Hybrid (`[GBDT+IGN, TCN]`): `{[round(float(x), 4) for x in w_hyb]}`" if w_hyb is not None else "")
        )
        md_lines.append("")

        # Regime breakdown (Fresh vs Continuation)
        regime_res = {}
        md_lines.append(f"### Horizon `{h}` — Fresh Ignitions vs Active Continuations")
        md_lines.append("")
        md_lines.append("| Nhóm mẫu | N | Pos % | Base `PR-AUC` | **`{}` `PR-AUC`** | Base `F1` | **`{}` `F1`** | Base `R` | **`{}` `R`** |".format(best_key, best_key, best_key))
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rname, rmask in [
            ("Fresh (fire_self_3d == 0)", test_f3 == 0.0),
            ("Recent (fire_self_3d > 0)", test_f3 > 0.0),
            ("Active yesterday (fire_self_1d > 0)", test_f1 > 0.0),
        ]:
            mb = eval_metrics(yt[rmask], p_base_te[rmask], th_base)
            mn = eval_metrics(yt[rmask], best_cal_te[rmask], best_global_th)
            regime_res[rname] = {"n": int(rmask.sum()), "pos_rate": round(float(yt[rmask].mean()), 5), "baseline": mb, "v2": mn}
            md_lines.append(
                f"| {rname} | {rmask.sum():,} | {yt[rmask].mean()*100:.2f}% | {mb['pr_auc']:.5f} | "
                f"**{mn['pr_auc']:.5f}** ({mn['pr_auc']-mb['pr_auc']:+.5f}) | {mb['f1']:.4f} | **{mn['f1']:.4f}** | "
                f"{mb['recall']:.4f} | **{mn['recall']:.4f}** |"
            )
        md_lines.append("")

        # Ecoregion breakdown
        eco_res = {}
        md_lines.append(f"### Horizon `{h}` — Theo 6 Vùng sinh thái")
        md_lines.append("")
        md_lines.append("| Vùng | N | Pos % | Base `PR-AUC` | **v2 `PR-AUC`** | Base `F1` | **v2 `F1` (Global)** | **v2 `F1` (EcoTh)** | Base `R` | **v2 `R` (EcoTh)** | Eco Th |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for eco in sorted(np.unique(eco_test)):
            em = eco_test == eco
            mb = eval_metrics(yt[em], p_base_te[em], th_base)
            mng = eval_metrics(yt[em], best_cal_te[em], best_global_th)
            et = best_eco_ths.get(str(eco), best_global_th)
            mne = eval_metrics(yt[em], best_cal_te[em], et)
            eco_res[str(eco)] = {"baseline": mb, "v2_global": mng, "v2_ecoth": mne, "eco_th": et}
            md_lines.append(
                f"| `{eco}` | {em.sum():,} | {yt[em].mean()*100:.2f}% | {mb['pr_auc']:.4f} | "
                f"**{mng['pr_auc']:.4f}** ({mng['pr_auc']-mb['pr_auc']:+.4f}) | {mb['f1']:.4f} | **{mng['f1']:.4f}** | "
                f"**{mne['f1']:.4f}** | {mb['recall']:.4f} | **{mne['recall']:.4f}** | {et:.3f} |"
            )
        md_lines.append("")

        # Top features from saved joblib
        bundle_p = MODEL_V2_DIR / f"gbdt_v2_{h}.joblib"
        top_feats = joblib.load(bundle_p).get("top_features", []) if bundle_p.exists() else []
        if h == "24h" and top_feats:
            md_lines.append("### Top 20 Feature Importances (`24h`, GBDT v2 Blend Gain)")
            md_lines.append("")
            md_lines.append("| # | Feature | Importance |")
            md_lines.append("|---:|---|---:|")
            for idx, tf in enumerate(top_feats[:20], start=1):
                md_lines.append(f"| {idx} | `{tf['feature']}` | {tf['importance']:.5f} |")
            md_lines.append("")

        results["horizons"][h] = {
            "models": horizon_table,
            "weights_gbdt": {n: round(float(w), 4) for n, w in zip(g_names, w_gbdt)},
            "weights_ign": [round(float(x), 4) for x in w_ign],
            "weights_hybrid": [round(float(x), 4) for x in w_hyb] if w_hyb is not None else None,
            "regimes": regime_res,
            "ecoregions": eco_res,
            "top_features": top_feats,
        }

        if best_cal_va is not None and best_cal_te is not None:
            hybrid_npz_payload[f"val_{h}"] = np.asarray(best_cal_va, dtype=np.float32)
            hybrid_npz_payload[f"test_{h}"] = np.asarray(best_cal_te, dtype=np.float32)
            hybrid_meta["horizons"][h] = {
                "best_model": best_key,
                "calibrator": horizon_table[best_key]["calibrator"],
                "global_threshold": best_global_th,
                "ecoregion_thresholds": best_eco_ths,
                "weights_gbdt": {n: round(float(w), 4) for n, w in zip(g_names, w_gbdt)},
                "weights_ign": [round(float(x), 4) for x in w_ign],
                "weights_hybrid": [round(float(x), 4) for x in w_hyb] if w_hyb is not None else None,
                "test_metrics": horizon_table[best_key]["metrics"],
            }

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    if all(f"test_{h}" in hybrid_npz_payload for h in ("24h", "48h", "72h")):
        np.savez_compressed(OUT_HYBRID_NPZ, **hybrid_npz_payload)
        OUT_HYBRID_META.write_text(json.dumps(hybrid_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Benchmark] Exported hybrid predictions -> {OUT_HYBRID_NPZ}")
    print(f"\n[Benchmark] Saved {OUT_MD} & {OUT_JSON}")
    print("\n".join(md_lines[:60]))


if __name__ == "__main__":
    main()
