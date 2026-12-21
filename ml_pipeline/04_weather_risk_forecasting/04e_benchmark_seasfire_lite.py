"""Step 2 (SeasFire-VN-Lite Benchmark): Strict 1-to-1 comparison of `TeleViT_VN_Lite` and
`FireCastNet_VN_Lite` against original `TeleViT_VN`, `FireCastNet_VN`, `TCN_v2`,
`WildfireSTGNN_v3`, `Stage04_v3_SuperHybrid`, and `Stage 05 v4.5`.

Evaluates:
  1. Standalone neural architectures (Platt-calibrated on Val 2023-2024) on Test 2025-2026 (N=313,720).
  2. Extended `SuperHybrid_SeasFire_Lite` (`GBDT v3 + STGNN v3 + TCN v2 + TeleViT_VN_Lite + FireCastNet_VN_Lite`).
  3. Bonus blend test on Stage 05 v4.5 Test window (501 days, 2025-07-01..2026-11-13, N=230,460):
     checks whether adding TeleViT_VN_Lite / FireCastNet_VN_Lite logits (non-negative weights tuned
     strictly on Fusion Val 2024-07-01..2025-06-30) improves Stage 05 v4.5 ALL / Fresh / ĐNB PR-AUC.

Outputs:
  - models/weather_risk_seasfire/seasfire_lite_benchmark_summary.json
  - reports/STAGE04_SEASFIRE_LITE_REPORT.md
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
S4_V3_PATH = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v3.parquet"
SF_DIR = PROJECT_ROOT / "models" / "weather_risk_seasfire"
OUT_JSON = SF_DIR / "seasfire_lite_benchmark_summary.json"
OUT_MD = PROJECT_ROOT / "reports" / "STAGE04_SEASFIRE_LITE_REPORT.md"

_spec = importlib.util.spec_from_file_location("v45_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03e_train_multimodal_fusion_v45.py")
v45 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v45)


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


def opt_f1_th(yv: np.ndarray, pv: np.ndarray) -> float:
    o = np.argsort(-pv, kind="mergesort")
    ys, ps = yv[o].astype(np.float64), pv[o]
    tp = np.cumsum(ys)
    f1s = 2.0 * tp / (np.arange(1, len(ys) + 1) + max(float(ys.sum()), 1.0))
    m = (ps >= 0.08) & (ps <= 0.65)
    return float(ps[int(np.argmax(np.where(m, f1s, -1.0)))]) if np.any(m) else 0.25


def platt_cal(yv: np.ndarray, pv: np.ndarray, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lr = LogisticRegression(C=10.0).fit(sl(pv).reshape(-1, 1), yv)
    return (
        np.clip(lr.predict_proba(sl(pv).reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32),
        np.clip(lr.predict_proba(sl(pt).reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32),
    )


def eval_row(y: np.ndarray, p: np.ndarray, th: float, fr_m: np.ndarray, dnb_m: np.ndarray) -> dict[str, Any]:
    yp = (p >= th).astype(np.int32)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "f1": round(float(f1_score(y, yp, zero_division=0)), 5),
        "ece": round(compute_ece(y, p), 5),
        "fresh_pr": round(float(average_precision_score(y[fr_m], p[fr_m])), 5),
        "dnb_pr": round(float(average_precision_score(y[dnb_m], p[dnb_m])), 5),
        "dnb_f1": round(float(f1_score(y[dnb_m], yp[dnb_m], zero_division=0)), 4),
    }


def _load_hist_meta(name: str) -> dict[str, Any]:
    p = SF_DIR / f"{name}_history.json"
    if not p.exists():
        return {}
    obj = json.loads(p.read_text(encoding="utf-8"))
    return {
        "n_params": obj.get("n_params"),
        "best_ep": obj.get("best_ep"),
        "best_score": obj.get("best_score"),
        "elapsed_s": obj.get("elapsed_s"),
        "epochs_run": len(obj.get("history", [])),
    }


def main() -> None:
    t0 = time.time()
    print("[SeasFire-Lite Bench] Loading Stage 04 v3 metadata & predictions ...")
    df = pd.read_parquet(
        S4_V3_PATH,
        columns=["issue_date", "grid_id", "year", "ecoregion", "fire_self_3d", "target_fire_24h", "target_fire_48h", "target_fire_72h"],
    )
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    df_va = df[(df["year"] >= 2023) & (df["year"] <= 2024)].reset_index(drop=True)
    df_te = df[df["year"] >= 2025].reset_index(drop=True)
    fr_te = df_te["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
    dnb_te = (df_te["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()

    tcn = np.load(PROJECT_ROOT / "models" / "weather_risk_v2" / "tcn_v2_preds.npz")
    stgnn = np.load(PROJECT_ROOT / "models" / "weather_risk_v3" / "stgnn_v3_preds.npz")
    sup3 = np.load(PROJECT_ROOT / "models" / "weather_risk_v3" / "stage04_v3_superhybrid_preds.npz")
    tvit_orig = np.load(SF_DIR / "televit_vn_preds.npz")
    fcn_orig = np.load(SF_DIR / "firecastnet_vn_preds.npz")
    tvit_lite = np.load(SF_DIR / "televit_vn_lite_preds.npz")
    fcn_lite = np.load(SF_DIR / "firecastnet_vn_lite_preds.npz")
    gbdt3 = {h: np.load(PROJECT_ROOT / "models" / "weather_risk_v3" / f"gbdt_v3_preds_{h}.npz") for h in ("24h", "48h", "72h")}

    meta = {
        "TeleViT_VN (orig)": _load_hist_meta("televit_vn"),
        "FireCastNet_VN (orig)": _load_hist_meta("firecastnet_vn"),
        "TeleViT_VN_Lite": _load_hist_meta("televit_vn_lite"),
        "FireCastNet_VN_Lite": _load_hist_meta("firecastnet_vn_lite"),
    }
    summary: dict[str, Any] = {"model_meta": meta, "stage04": {}, "stage05_bonus": {}}

    # Aligned Val+Test dataframe for Stage 05 bonus check
    sf_va_df = df_va[["issue_date", "grid_id"]].copy()
    sf_te_df = df_te[["issue_date", "grid_id"]].copy()
    for h in ("24h", "48h", "72h"):
        sf_va_df[f"tv_lite_{h}"] = tvit_lite[f"val_{h}"]
        sf_va_df[f"fc_lite_{h}"] = fcn_lite[f"val_{h}"]
        sf_te_df[f"tv_lite_{h}"] = tvit_lite[f"test_{h}"]
        sf_te_df[f"fc_lite_{h}"] = fcn_lite[f"test_{h}"]
    sf_all_df = pd.concat([sf_va_df, sf_te_df], ignore_index=True)

    for h in ("24h", "48h", "72h"):
        yv = df_va[f"target_fire_{h}"].to_numpy(dtype=np.int32)
        yt = df_te[f"target_fire_{h}"].to_numpy(dtype=np.int32)

        p_tcn_v, p_tcn_t = tcn[f"val_{h}"], tcn[f"test_{h}"]
        p_st_v, p_st_t = stgnn[f"val_{h}"], stgnn[f"test_{h}"]
        p_tvo_v, p_tvo_t = tvit_orig[f"val_{h}"], tvit_orig[f"test_{h}"]
        p_fco_v, p_fco_t = fcn_orig[f"val_{h}"], fcn_orig[f"test_{h}"]
        p_tvl_v, p_tvl_t = tvit_lite[f"val_{h}"], tvit_lite[f"test_{h}"]
        p_fcl_v, p_fcl_t = fcn_lite[f"val_{h}"], fcn_lite[f"test_{h}"]
        p_s3_v, p_s3_t = sup3[f"val_{h}"], sup3[f"test_{h}"]
        p_g3_v = (gbdt3[h]["val_lgb"] + gbdt3[h]["val_xgb"] + gbdt3[h]["val_cat"]) / 3.0
        p_g3_t = (gbdt3[h]["test_lgb"] + gbdt3[h]["test_xgb"] + gbdt3[h]["test_cat"]) / 3.0

        # Non-negative logit blend tuned strictly on Val 2023-2024:
        # [GBDTv3, STGNNv3, TCNv2, TeleViT_VN_Lite, FireCastNet_VN_Lite]
        Lv = np.column_stack([sl(p_g3_v), sl(p_st_v), sl(p_tcn_v), sl(p_tvl_v), sl(p_fcl_v)])
        Lt = np.column_stack([sl(p_g3_t), sl(p_st_t), sl(p_tcn_t), sl(p_tvl_t), sl(p_fcl_t)])
        w_opt = minimize(
            lambda w: -float(
                np.mean(
                    yv * np.log(np.clip(expit(Lv @ w), 1e-6, 1 - 1e-6))
                    + (1 - yv) * np.log(1 - np.clip(expit(Lv @ w), 1e-6, 1 - 1e-6))
                )
            ),
            np.array([0.4, 0.2, 0.1, 0.15, 0.15]),
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * 5,
        ).x
        w_norm = w_opt / max(w_opt.sum(), 1e-8)
        p_sl_v = expit(Lv @ w_opt)
        p_sl_t = expit(Lt @ w_opt)

        h_out = {}
        for nm, pv, pt in (
            ("TCN_v2", p_tcn_v, p_tcn_t),
            ("WildfireSTGNN_v3", p_st_v, p_st_t),
            ("TeleViT_VN (orig)", p_tvo_v, p_tvo_t),
            ("FireCastNet_VN (orig)", p_fco_v, p_fco_t),
            ("TeleViT_VN_Lite", p_tvl_v, p_tvl_t),
            ("FireCastNet_VN_Lite", p_fcl_v, p_fcl_t),
            ("Stage04_v3_SuperHybrid", p_s3_v, p_s3_t),
            ("SuperHybrid_SeasFire_Lite", p_sl_v, p_sl_t),
        ):
            pv_c, pt_c = platt_cal(yv, pv, pt)
            th = opt_f1_th(yv, pv_c)
            h_out[nm] = eval_row(yt, pt_c, th, fr_te, dnb_te)
        h_out["blend_weights"] = {
            k: round(float(v), 3)
            for k, v in zip(("GBDTv3", "STGNNv3", "TCNv2", "TeleViT_VN_Lite", "FireCastNet_VN_Lite"), w_norm)
        }
        summary["stage04"][h] = h_out
        print(
            f"  [S4 {h}] STGNN={h_out['WildfireSTGNN_v3']['pr_auc']:.5f} | "
            f"TV_orig={h_out['TeleViT_VN (orig)']['pr_auc']:.5f}->Lite={h_out['TeleViT_VN_Lite']['pr_auc']:.5f} | "
            f"FC_orig={h_out['FireCastNet_VN (orig)']['pr_auc']:.5f}->Lite={h_out['FireCastNet_VN_Lite']['pr_auc']:.5f} | "
            f"SupV3={h_out['Stage04_v3_SuperHybrid']['pr_auc']:.5f}->SupLite={h_out['SuperHybrid_SeasFire_Lite']['pr_auc']:.5f} | "
            f"w={h_out['blend_weights']}"
        )

    # Bonus: Check adding TeleViT_VN_Lite + FireCastNet_VN_Lite logits on top of Stage 05 v4.5!
    print("[SeasFire-Lite Bench] Checking Stage 05 v4.5 + SeasFire-Lite bonus blend ...")
    art_v45 = joblib.load(PROJECT_ROOT / "models" / "fusion_v45" / "multimodal_fusion_v45.joblib")
    base = pd.read_parquet(v45.FUSION_V3_PATH)
    base["issue_date"] = base["issue_date"].astype(str)
    base["grid_id"] = base["grid_id"].astype(str)
    base = (
        base.merge(pd.read_parquet(v45.LUNAR_PATH), on="issue_date", how="left")
        .merge(pd.read_parquet(v45.OSM_PATH), on="grid_id", how="left")
        .merge(pd.read_parquet(v45.WC_PATH), on="grid_id", how="left")
        .sort_values(["issue_date", "grid_id"])
        .reset_index(drop=True)
    )
    nwp_b = pd.read_parquet(v45.NWP_BASE_PATH)
    nwp_b["issue_date"] = nwp_b["issue_date"].astype(str)
    nwp_b["grid_id"] = nwp_b["grid_id"].astype(str)
    nwp_r = pd.read_parquet(v45.NWP_RICH_PATH)
    nwp_r["issue_date"] = nwp_r["issue_date"].astype(str)
    nwp_r["grid_id"] = nwp_r["grid_id"].astype(str)
    grids = sorted(base["grid_id"].unique().tolist())
    df_f = v45.prepare_dataset(base, nwp_b, nwp_r, None, art_v45["heat_map"], art_v45["eco_map"], v45.build_adj_3x3(grids), len(grids))
    df_f = df_f.merge(sf_all_df, on=["issue_date", "grid_id"], how="left")

    miss_tv = int(df_f.loc[df_f["issue_date"] >= "2024-07-01", "tv_lite_24h"].isna().sum())
    miss_fc = int(df_f.loc[df_f["issue_date"] >= "2024-07-01", "fc_lite_24h"].isna().sum())
    assert miss_tv == 0 and miss_fc == 0, f"Missing SeasFire-Lite alignment on Fusion Val/Test: tv={miss_tv}, fc={miss_fc}"

    va_f = df_f[(df_f["issue_date"] >= "2024-07-01") & (df_f["issue_date"] <= "2025-06-30")].reset_index(drop=True)
    te_f = df_f[df_f["issue_date"] >= "2025-07-01"].reset_index(drop=True)
    g_va_f = (va_f["forest_prob"].to_numpy() >= 0.15) & va_f["is_forest_eligible"].to_numpy(dtype=bool)
    g_te_f = (te_f["forest_prob"].to_numpy() >= 0.15) & te_f["is_forest_eligible"].to_numpy(dtype=bool)
    fr_te_f = te_f["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
    if "ecoregion" in te_f.columns:
        dnb_te_f = (te_f["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()
    else:
        eco_dnb_id = art_v45["eco_map"].get("dong_nam_bo", -999)
        dnb_te_f = (te_f["eco_id"].to_numpy() == eco_dnb_id)

    for h in ("24h", "48h", "72h"):
        b = art_v45["channel_B"][h]

        def _pred(sub: pd.DataFrame, gm: np.ndarray) -> np.ndarray:
            zb = sl(sub.loc[gm, f"weather_risk_{h}"].to_numpy())
            X = sub.loc[gm, b["feature_cols"]].astype(np.float32)
            D = np.column_stack([
                b["lgbm"].predict(X, raw_score=True),
                b["lgbm_fresh"].predict(X, raw_score=True),
                b["xgb"].predict(xgb.DMatrix(X, base_margin=zb), output_margin=True) - zb,
                b["cat"].predict(Pool(X, baseline=zb), prediction_type="RawFormulaVal") - zb,
                sl(b["lr"].predict_proba(b["scaler"].transform(sub.loc[gm, v45.LIN_COLS].astype(np.float32)))[:, 1]) - zb,
            ])
            zf = zb + b["alpha"] * (D @ np.array(b["coefs"]))
            p = np.zeros(len(sub), dtype=np.float32)
            p[gm] = np.clip(b["platt"].predict_proba(zf.reshape(-1, 1))[:, 1], 0.0, 1.0)
            return p

        pv45 = _pred(va_f, g_va_f)
        pt45 = _pred(te_f, g_te_f)
        yv = va_f[f"gt_forecast_risk_{h}"].to_numpy(dtype=np.int32)
        yt = te_f[f"gt_forecast_risk_{h}"].to_numpy(dtype=np.int32)

        lv = np.column_stack([
            sl(pv45[g_va_f]),
            sl(va_f.loc[g_va_f, f"tv_lite_{h}"].to_numpy()),
            sl(va_f.loc[g_va_f, f"fc_lite_{h}"].to_numpy()),
        ])
        lt = np.column_stack([
            sl(pt45[g_te_f]),
            sl(te_f.loc[g_te_f, f"tv_lite_{h}"].to_numpy()),
            sl(te_f.loc[g_te_f, f"fc_lite_{h}"].to_numpy()),
        ])
        co = minimize(
            lambda c: -float(
                np.mean(
                    yv[g_va_f] * np.log(np.clip(expit(lv @ c), 1e-6, 1 - 1e-6))
                    + (1 - yv[g_va_f]) * np.log(1 - np.clip(expit(lv @ c), 1e-6, 1 - 1e-6))
                )
            ),
            np.array([0.8, 0.1, 0.1]),
            method="L-BFGS-B",
            bounds=[(0.0, 1.5)] * 3,
        ).x
        pt_nn = np.zeros(len(te_f), dtype=np.float32)
        pt_nn[g_te_f] = expit(lt @ co)

        pr_base = float(average_precision_score(yt, pt45))
        pr_nn = float(average_precision_score(yt, pt_nn))
        fr_base = float(average_precision_score(yt[fr_te_f], pt45[fr_te_f]))
        fr_nn = float(average_precision_score(yt[fr_te_f], pt_nn[fr_te_f]))
        dnb_base = float(average_precision_score(yt[dnb_te_f], pt45[dnb_te_f]))
        dnb_nn = float(average_precision_score(yt[dnb_te_f], pt_nn[dnb_te_f]))
        summary["stage05_bonus"][h] = {
            "v45_all_pr": round(pr_base, 5),
            "v45_plus_lite_all_pr": round(pr_nn, 5),
            "delta_all": round(pr_nn - pr_base, 5),
            "v45_fresh_pr": round(fr_base, 5),
            "v45_plus_lite_fresh_pr": round(fr_nn, 5),
            "delta_fresh": round(fr_nn - fr_base, 5),
            "v45_dnb_pr": round(dnb_base, 5),
            "v45_plus_lite_dnb_pr": round(dnb_nn, 5),
            "delta_dnb": round(dnb_nn - dnb_base, 5),
            "coefs_nonneg": [round(float(x), 4) for x in co],
        }
        print(
            f"  [S5 {h}] v4.5={pr_base:.5f}->+Lite={pr_nn:.5f} (Δ={pr_nn-pr_base:+.5f}) | "
            f"Fresh: {fr_base:.5f}->{fr_nn:.5f} (Δ={fr_nn-fr_base:+.5f}) | "
            f"ĐNB: {dnb_base:.5f}->{dnb_nn:.5f} (Δ={dnb_nn-dnb_base:+.5f}) | "
            f"coefs={summary['stage05_bonus'][h]['coefs_nonneg']}"
        )

    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# BÁO CÁO `TeleViT-VN-Lite` & `FireCastNet-VN-Lite` TRÊN LƯỚI VIỆT NAM `0.25°`",
        "",
        "- **Cùng chuẩn đối sánh 1-1 với `WildfireSTGNN_v3` & bản gốc `03i`:** `weather_forecast_grid_features_v3.parquet`, Train `2012–2022`, Val `2023–2024`, Test `2025–2026` (`N = 313,720`), chuỗi `L = 14` ngày, loss weighted-BCE y hệt.",
        "- Cách ly hoàn toàn trong `models/weather_risk_seasfire/` (`*_lite*`) — không ghi đè production / `v2` / `v3` / `v4` / `v4.5` / `v4.6` / `v5_fresh` hay bản gốc `televit_vn` / `firecastnet_vn`.",
        "",
        "## 0. Tổng quan Tham số & Hội tụ (Kiểm chứng chống Overfitting)",
        "",
        "| Mô hình | `n_params` | `best_ep` | `epochs_run` | `best_val_score` | `elapsed_s` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for nm, m in meta.items():
        np_str = f"{m['n_params']:,}" if m.get("n_params") is not None else "N/A (orig)"
        md.append(
            f"| `{nm}` | {np_str} | {m.get('best_ep', 'N/A')} | {m.get('epochs_run', 'N/A')} | "
            f"{m.get('best_score', 'N/A')} | {m.get('elapsed_s', 'N/A')} |"
        )
    md += [
        "",
        "## 1. Stage 04 Benchmark (Platt-calibrated trên Val `2023–2024`, Test `2025–2026`)",
        "",
    ]
    model_order = (
        "TCN_v2",
        "WildfireSTGNN_v3",
        "TeleViT_VN (orig)",
        "FireCastNet_VN (orig)",
        "TeleViT_VN_Lite",
        "FireCastNet_VN_Lite",
        "Stage04_v3_SuperHybrid",
        "SuperHybrid_SeasFire_Lite",
    )
    for h in ("24h", "48h", "72h"):
        hr = summary["stage04"][h]
        st_pr = hr["WildfireSTGNN_v3"]["pr_auc"]
        tv_d = hr["TeleViT_VN_Lite"]["pr_auc"] - hr["TeleViT_VN (orig)"]["pr_auc"]
        fc_d = hr["FireCastNet_VN_Lite"]["pr_auc"] - hr["FireCastNet_VN (orig)"]["pr_auc"]
        md += [
            f"### Horizon `{h}`",
            "",
            "| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs ST-GNN v3`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `ĐNB F1` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for nm in model_order:
            r = hr[nm]
            md.append(
                f"| `{nm}` | {r['roc_auc']:.5f} | **{r['pr_auc']:.5f}** | **{r['pr_auc']-st_pr:+.5f}** | "
                f"{r['f1']:.5f} | {r['ece']:.5f} | **{r['fresh_pr']:.5f}** | **{r['dnb_pr']:.5f}** | {r['dnb_f1']:.4f} |"
            )
        md += [
            "",
            f"- **Lite vs Orig:** `TeleViT_VN_Lite Δ={tv_d:+.5f}` | `FireCastNet_VN_Lite Δ={fc_d:+.5f}`",
            f"- Trọng số tối ưu `SuperHybrid_SeasFire_Lite`: `{hr['blend_weights']}`",
            "",
        ]

    md += [
        "## 2. Bonus — Ghép `TeleViT_VN_Lite + FireCastNet_VN_Lite` vào `Stage 05 v4.5` (`N = 230,460`, `501` ngày)",
        "",
        "| Horizon | `v4.5 ALL PR` | **`+Lite ALL PR`** | **`Δ ALL`** | `v4.5 Fresh PR` | **`+Lite Fresh PR`** | **`Δ Fresh`** | `v4.5 ĐNB PR` | **`+Lite ĐNB PR`** | **`Δ ĐNB`** | `Coefs [v4.5, TV_L, FC_L]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for h in ("24h", "48h", "72h"):
        b = summary["stage05_bonus"][h]
        md.append(
            f"| `{h}` | {b['v45_all_pr']:.5f} | **{b['v45_plus_lite_all_pr']:.5f}** | **{b['delta_all']:+.5f}** | "
            f"{b['v45_fresh_pr']:.5f} | **{b['v45_plus_lite_fresh_pr']:.5f}** | **{b['delta_fresh']:+.5f}** | "
            f"{b['v45_dnb_pr']:.5f} | **{b['v45_plus_lite_dnb_pr']:.5f}** | **{b['delta_dnb']:+.5f}** | "
            f"`{b['coefs_nonneg']}` |"
        )
    md.append("")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[SeasFire-Lite Bench] DONE in {time.time()-t0:.1f}s -> {OUT_JSON}, {OUT_MD}")


if __name__ == "__main__":
    main()
