"""Step 2 (Stage 05 v4.6): Strict 1-to-1 ablation adding annual causal Hansen GFC-2025-v1.13
(30m forest loss y-1..y-5 + dynamic forest-recentloss edge density) on top of Stage 05 v4.5.

Val (2024-07-01..2025-06-30) and Test (2025-07-01..2026-11-13) remain 100% pure `previous-runs-api`.
Isolated under models/fusion_v46/ and reports/STAGE05_V46_HANSEN_REPORT.md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion"))
import importlib.util

_spec = importlib.util.spec_from_file_location("v45_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03e_train_multimodal_fusion_v45.py")
v45 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v45)

HANSEN_PATH = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external" / "hansen_gfc_annual_460grid_2012_2026.parquet"
OUT_DIR = PROJECT_ROOT / "models" / "fusion_v46"
MODEL_OUT = OUT_DIR / "multimodal_fusion_v46.joblib"
METRICS_OUT = OUT_DIR / "metrics_fusion_v46.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V46_HANSEN_REPORT.md"

HANSEN_COLS = [
    "hansen_forest_frac",
    "hansen_loss_1y",
    "hansen_loss_2y",
    "hansen_loss_3y",
    "hansen_loss_5y",
    "hansen_loss_accel",
    "hansen_edge_forest_recentloss",
    "hansen_edge_forest_total",
    "hansen_forest_frag",
    "hansen_loss_1y_3x3",
    "hansen_loss_3y_3x3",
    "hansen_edge_recentloss_3x3",
    # Causal physical interactions
    "hansen_loss_1y_x_vpd",
    "hansen_edge_recentloss_x_ffdi",
    "hansen_loss_3y_x_eco_wave",
    "hansen_edge_recentloss_x_thanh_minh",
]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)

    print("[Fusion v4.6] Loading v4.5 dataset + Hansen GFC-2025-v1.13 annual ...")
    base = pd.read_parquet(v45.FUSION_V3_PATH)
    base["issue_date"] = base["issue_date"].astype(str)
    base["grid_id"] = base["grid_id"].astype(str)
    lunar = pd.read_parquet(v45.LUNAR_PATH)
    osm = pd.read_parquet(v45.OSM_PATH)
    wc = pd.read_parquet(v45.WC_PATH)
    base = base.merge(lunar, on="issue_date", how="left").merge(osm, on="grid_id", how="left").merge(wc, on="grid_id", how="left")
    base = base.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    nwp_base = pd.read_parquet(v45.NWP_BASE_PATH)
    nwp_base["issue_date"] = nwp_base["issue_date"].astype(str)
    nwp_base["grid_id"] = nwp_base["grid_id"].astype(str)
    nwp_rich = pd.read_parquet(v45.NWP_RICH_PATH)
    nwp_rich["issue_date"] = nwp_rich["issue_date"].astype(str)
    nwp_rich["grid_id"] = nwp_rich["grid_id"].astype(str)
    nwp_hist = pd.read_parquet(v45.NWP_HIST_PATH)
    nwp_hist["issue_date"] = nwp_hist["issue_date"].astype(str)
    nwp_hist["grid_id"] = nwp_hist["grid_id"].astype(str)

    grids = sorted(base["grid_id"].unique().tolist())
    n_g = len(grids)
    adj = v45.build_adj_3x3(grids)
    tr_mask_base = base["issue_date"] <= "2024-06-30"
    hm = v45.learn_heat_map(base.loc[tr_mask_base])
    eco_map = {e: i for i, e in enumerate(sorted(base["ecoregion"].astype(str).unique().tolist()))}

    df = v45.prepare_dataset(base, nwp_base, nwp_rich, nwp_hist, hm, eco_map, adj, n_g)
    # Merge annual causal Hansen GFC-2025-v1.13 by (grid_id, year)
    df["year"] = df["issue_date"].str[:4].astype(np.int32)
    hansen = pd.read_parquet(HANSEN_PATH)
    hansen["grid_id"] = hansen["grid_id"].astype(str)
    hansen["year"] = hansen["year"].astype(np.int32)
    orig_len = len(df)
    df = df.merge(hansen, on=["grid_id", "year"], how="left")
    assert len(df) == orig_len
    assert int(df["hansen_loss_1y"].isna().sum()) == 0, "Missing Hansen rows!"
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    # Causal interactions with dynamic annual loss & edge
    vpd = df["vpd_max_kpa"].to_numpy(dtype=np.float32)
    ffdi = df["nwp_ffdi_proxy_t1"].to_numpy(dtype=np.float32)
    log_eco = np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))
    tm = df["is_thanh_minh_window"].to_numpy(dtype=np.float32)

    df["hansen_loss_1y_x_vpd"] = (df["hansen_loss_1y"].to_numpy(dtype=np.float32) * vpd).astype(np.float32)
    df["hansen_edge_recentloss_x_ffdi"] = (df["hansen_edge_forest_recentloss"].to_numpy(dtype=np.float32) * ffdi).astype(np.float32)
    df["hansen_loss_3y_x_eco_wave"] = (df["hansen_loss_3y"].to_numpy(dtype=np.float32) * log_eco).astype(np.float32)
    df["hansen_edge_recentloss_x_thanh_minh"] = (df["hansen_edge_forest_recentloss"].to_numpy(dtype=np.float32) * tm).astype(np.float32)

    tr_m = df["issue_date"] <= "2024-06-30"
    va_m = (df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")
    te_m = df["issue_date"] >= "2025-07-01"
    tr = df.loc[tr_m].reset_index(drop=True)
    va = df.loc[va_m].reset_index(drop=True)
    te = df.loc[te_m].reset_index(drop=True)
    va_days = va["issue_date"].nunique()
    te_days = te["issue_date"].nunique()

    g_tr = (tr["forest_prob"].to_numpy() >= 0.15) & tr["is_forest_eligible"].to_numpy(dtype=bool)
    g_va = (va["forest_prob"].to_numpy() >= 0.15) & va["is_forest_eligible"].to_numpy(dtype=bool)
    g_te = (te["forest_prob"].to_numpy() >= 0.15) & te["is_forest_eligible"].to_numpy(dtype=bool)
    fr_te = te["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
    dnb_te = (te["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()

    cols_v45 = [c for c in (v45.BASE_B_COLS + v45.HUMAN_COLS + v45.NWP_BASE_COLS + v45.NWP_RICH_COLS) if c in tr.columns]
    cols_v46 = cols_v45 + HANSEN_COLS

    # Diagnostic correlations on Test Fresh 24h & Dong Nam Bo 24h
    probe = [
        "hansen_forest_frac", "hansen_loss_1y", "hansen_loss_3y", "hansen_loss_accel",
        "hansen_edge_forest_recentloss", "hansen_edge_forest_total", "hansen_forest_frag",
        "hansen_loss_1y_x_vpd", "hansen_edge_recentloss_x_ffdi", "hansen_loss_3y_x_eco_wave",
    ]
    fr_corr = {c: round(float(te.loc[fr_te, c].corr(te.loc[fr_te, "gt_forecast_risk_24h"])), 4) for c in probe}
    dnb_corr = {c: round(float(te.loc[dnb_te, c].corr(te.loc[dnb_te, "gt_forecast_risk_24h"])), 4) for c in probe}
    print(f"[Fusion v4.6] Test Fresh 24h corr(hansen): {fr_corr}")
    print(f"[Fusion v4.6] Test DNB   24h corr(hansen): {dnb_corr}")

    results: dict[str, Any] = {"test_fresh_corrs": fr_corr, "test_dnb_corrs": dnb_corr, "horizons": {}}
    saved_models: dict[str, Any] = {}

    for h in ("24h", "48h", "72h"):
        print(f"\n=== Horizon {h} ===")
        tcol = f"gt_forecast_risk_{h}"
        yv = va[tcol].to_numpy(dtype=np.int32)
        yt = te[tcol].to_numpy(dtype=np.int32)

        pv0, pt0, inf0 = v45.fit_multi_gbdt_freshboost(h, cols_v45, tr, va, te, g_tr, g_va, g_te)
        pv1, pt1, inf1 = v45.fit_multi_gbdt_freshboost(h, cols_v46, tr, va, te, g_tr, g_va, g_te)

        th0 = v45.opt_f1_th(yv, pv0)
        th1 = v45.opt_f1_th(yv, pv1)

        # Matched alert count vs v4.5
        tot0 = int(((pt0 >= th0)).sum())
        th1_m_all = float(np.sort(pt1)[-tot0])
        tot0_f = int(((pt0[fr_te] >= th0)).sum())
        th1_m_fr = float(np.sort(pt1[fr_te])[-tot0_f])

        # Find Hansen feature ranks inside M1 LightGBM gain share
        imp_all = inf1["bundle"]["lgbm"].feature_importance(importance_type="gain")
        imp_all = imp_all / (imp_all.sum() + 1e-12)
        ranked = sorted(zip(cols_v46, imp_all), key=lambda x: x[1], reverse=True)
        hansen_ranks = [{"rank": i + 1, "feature": c, "importance": round(float(v), 5)} for i, (c, v) in enumerate(ranked) if c in HANSEN_COLS][:8]

        h_res = {
            "M0_v45": {
                "all": v45.eval_counts(yt, pt0, th0, te_days),
                "fresh": v45.eval_counts(yt[fr_te], pt0[fr_te], th0, te_days),
                "dnb": v45.eval_counts(yt[dnb_te], pt0[dnb_te], th0, te_days),
                "val_pr_auc": round(inf0["val_pr_auc"], 5),
                "coefs": inf0["coefs"],
                "alpha": inf0["alpha"],
            },
            "M1_v46_Hansen": {
                "all": v45.eval_counts(yt, pt1, th1, te_days),
                "fresh": v45.eval_counts(yt[fr_te], pt1[fr_te], th1, te_days),
                "dnb": v45.eval_counts(yt[dnb_te], pt1[dnb_te], th1, te_days),
                "val_pr_auc": round(inf1["val_pr_auc"], 5),
                "coefs": inf1["coefs"],
                "alpha": inf1["alpha"],
                "top_features": inf1["top_features"],
                "hansen_ranks": hansen_ranks,
            },
            "M1_matched_v45_all": v45.eval_counts(yt, pt1, th1_m_all, te_days),
            "M1_matched_v45_fresh": v45.eval_counts(yt[fr_te], pt1[fr_te], th1_m_fr, te_days),
        }
        results["horizons"][h] = h_res
        saved_models[h] = inf1["bundle"]

        a0, a1 = h_res["M0_v45"]["all"], h_res["M1_v46_Hansen"]["all"]
        f0, f1 = h_res["M0_v45"]["fresh"], h_res["M1_v46_Hansen"]["fresh"]
        d0, d1 = h_res["M0_v45"]["dnb"], h_res["M1_v46_Hansen"]["dnb"]
        print(f"  M0 v4.5     | PR={a0['pr_auc']:.5f} (val={inf0['val_pr_auc']:.5f}) | F1={a0['f1']:.5f} | FreshPR={f0['pr_auc']:.5f} | DNB_PR={d0['pr_auc']:.5f} | ECE={a0['ece']:.5f}")
        print(f"  M1 +Hansen  | PR={a1['pr_auc']:.5f} (Δ={a1['pr_auc']-a0['pr_auc']:+.5f}, val={inf1['val_pr_auc']:.5f}) | F1={a1['f1']:.5f} | FreshPR={f1['pr_auc']:.5f} (Δ={f1['pr_auc']-f0['pr_auc']:+.5f}) | DNB_PR={d1['pr_auc']:.5f} (Δ={d1['pr_auc']-d0['pr_auc']:+.5f}) | ECE={a1['ece']:.5f}")
        print(f"  Top Hansen ranks: {hansen_ranks[:5]}")

    joblib.dump({"stage": "05_multimodal_fusion_v46_hansen", "channel_B": saved_models, "heat_map": hm, "eco_map": eco_map}, MODEL_OUT, compress=3)
    METRICS_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# BÁO CÁO ABLATION STAGE 05 v4.6 — THÊM `Hansen GFC-2025-v1.13` (MẤT RỪNG & BÌA RỪNG ĐỘNG `y-1`)",
        "",
        "- **Nguồn động theo năm (`2012..2026`, `30m`, nhân quả chặt `lossyear <= y - 2001`):** `hansen_gfc_annual_460grid_2012_2026.parquet` (`0` null, dự báo `2026` dùng dữ liệu mất rừng tới hết `2025`).",
        "- **Val & Test:** giữ nguyên **100% `previous-runs-api`**, Test `2025-07-01..2026-11-13` (`501` ngày, `N = 230,460`). Không ghi đè production/`v2`/`v3`/`v4`/`v4.5`.",
        "",
        "## 1. Tương quan Test `24h` của các đặc trưng Hansen động",
        f"- **Fresh (`24h`):** `{fr_corr}`",
        f"- **Đông Nam Bộ (`24h`):** `{dnb_corr}`",
        "",
        "## 2. So sánh 1-1 `v4.5` vs `v4.6 (+Hansen Annual)`",
        "",
    ]
    for h in ("24h", "48h", "72h"):
        hr = results["horizons"][h]
        m0, m1 = hr["M0_v45"], hr["M1_v46_Hansen"]
        a0, a1 = m0["all"], m1["all"]
        f0, f1 = m0["fresh"], m1["fresh"]
        d0, d1 = m0["dnb"], m1["dnb"]
        md += [
            f"### Horizon `{h}`",
            "",
            "| Cấu hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `M0_v45` | {a0['roc_auc']:.5f} | **{a0['pr_auc']:.5f}** | +0.00000 | {a0['f1']:.5f} | {a0['ece']:.5f} | **{f0['pr_auc']:.5f}** | **{d0['pr_auc']:.5f}** | {a0['rec_p75']*100:.1f}% | {a0['rec_p80']*100:.1f}% |",
            f"| **`M1_v46_Hansen`** | {a1['roc_auc']:.5f} | **{a1['pr_auc']:.5f}** | **{a1['pr_auc']-a0['pr_auc']:+.5f}** | {a1['f1']:.5f} | {a1['ece']:.5f} | **{f1['pr_auc']:.5f}** | **{d1['pr_auc']:.5f}** | {a1['rec_p75']*100:.1f}% | {a1['rec_p80']*100:.1f}% |",
            "",
            "| Nhóm | Mô hình | Tổng báo (`/d`) | **Báo đúng (`TP`)** | **Báo giả (`FP`)** | **Còn thiếu (`FN`)** | `Prec` | `Rec` |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            f"| ALL | `v4.5` | {a0['alerts']:,} ({a0['alerts_per_day']:.1f}/d) | **{a0['tp']:,}** | {a0['fp']:,} | {a0['fn']:,} | {a0['precision']*100:.1f}% | {a0['recall']*100:.1f}% |",
            f"| ALL | **`v4.6 (+Hansen)`** | {a1['alerts']:,} ({a1['alerts_per_day']:.1f}/d) | **{a1['tp']:,}** | {a1['fp']:,} | {a1['fn']:,} | {a1['precision']*100:.1f}% | {a1['recall']*100:.1f}% |",
            f"| ALL | `↳ v4.6 (cùng số báo v4.5)` | {hr['M1_matched_v45_all']['alerts']:,} ({hr['M1_matched_v45_all']['alerts_per_day']:.1f}/d) | **{hr['M1_matched_v45_all']['tp']:,}** | {hr['M1_matched_v45_all']['fp']:,} | {hr['M1_matched_v45_all']['fn']:,} | {hr['M1_matched_v45_all']['precision']*100:.1f}% | {hr['M1_matched_v45_all']['recall']*100:.1f}% |",
            f"| Fresh | `v4.5` | {f0['alerts']:,} ({f0['alerts_per_day']:.1f}/d) | **{f0['tp']:,}** | {f0['fp']:,} | {f0['fn']:,} | {f0['precision']*100:.1f}% | {f0['recall']*100:.1f}% |",
            f"| Fresh | **`v4.6 (+Hansen)`** | {f1['alerts']:,} ({f1['alerts_per_day']:.1f}/d) | **{f1['tp']:,}** | {f1['fp']:,} | {f1['fn']:,} | {f1['precision']*100:.1f}% | {f1['recall']*100:.1f}% |",
            f"| Fresh | `↳ v4.6 (cùng số báo v4.5)` | {hr['M1_matched_v45_fresh']['alerts']:,} ({hr['M1_matched_v45_fresh']['alerts_per_day']:.1f}/d) | **{hr['M1_matched_v45_fresh']['tp']:,}** | {hr['M1_matched_v45_fresh']['fp']:,} | {hr['M1_matched_v45_fresh']['fn']:,} | {hr['M1_matched_v45_fresh']['precision']*100:.1f}% | {hr['M1_matched_v45_fresh']['recall']*100:.1f}% |",
            "",
            f"- Top thứ hạng biến Hansen (`{h}` LightGBM gain): `{m1['hansen_ranks'][:5]}`",
            "",
        ]

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Fusion v4.6] ALL DONE in {time.time()-t0:.1f}s -> {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD}")


if __name__ == "__main__":
    main()
