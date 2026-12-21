"""Step 4 (Stage 04 v3 — Modal L4 GPU): Strictly Causal Expanding-Window OOF Predictions
for Stage 05 v3 (recomputing ALL Train-only climatologies/anomalies/fresh-clims inside each fold!).

Runs 3 parallel causal OOF folds on Modal L4 GPUs against `/vol/weather_forecast_grid_features_v3.parquet`:
  - fold1: train <= 2021-12-31, es = 2022 H1, predict 2022-07-01..2023-06-30
  - fold2: train <= 2022-12-31, es = 2023 H1, predict 2023-07-01..2024-06-30
  - fold3: train <= 2023-12-31, es = 2024 H1, predict 2024-07-01..2025-06-30
Each fold trains: Global GBDT v3 (LGB + XGB CUDA + CatBoost GPU) + Fresh Specialist (LGB + CAT)
+ WildfireSTGNN (2D Graph + Dilated Temporal Conv), blends & smooth-Platt calibrates strictly on `es`.
Then stitches with Fold 4 (`2025-07-01..2026-11-13`) from `stage04_v3_superhybrid_preds.npz`.

Run (outside sandbox for Modal auth):
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03f_generate_stage04_v3_oof_modal.py
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
V3_DIR = PROJECT_ROOT / "models" / "weather_risk_v3"
SUPER_NPZ_PATH = V3_DIR / "stage04_v3_superhybrid_preds.npz"
OOF_OUT_PATH = V3_DIR / "stage04_v3_oof_2022h2_2026.parquet"
OOF_META_PATH = V3_DIR / "stage04_v3_oof_meta.json"

VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v3.parquet"

HORIZON_TARGET = {"24h": "target_fire_24h", "48h": "target_fire_48h", "72h": "target_fire_72h"}
NON_FEATURE_COLS = {"grid_id", "issue_date", "year", "ecoregion", "target_fire_24h", "target_fire_48h", "target_fire_72h"}
FOCUS_ECOREGIONS = {"dong_nam_bo", "bac_trung_bo", "dong_bac"}

try:
    import modal

    app = modal.App("wildfire-stage04-v3-oof")
    vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=False)
except ImportError:
    modal, app, vol = None, None, None


if app is not None:
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1")
        .pip_install(
            "numpy", "pandas", "pyarrow", "scikit-learn", "scipy",
            "lightgbm", "xgboost", "catboost", "torch",
        )
    )

    @app.function(image=_IMAGE, gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
    def run_stage04_v3_oof_fold(fold_cfg: dict[str, str]) -> dict[str, Any]:
        import lightgbm as lgb
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import xgboost as xgb
        from catboost import CatBoostClassifier
        from scipy.optimize import minimize
        from scipy.special import expit, logit
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
        from torch.utils.data import DataLoader, Dataset

        fname = fold_cfg["name"]
        tr_end, es_st, es_end, pr_st, pr_end = fold_cfg["train_end"], fold_cfg["es_start"], fold_cfg["es_end"], fold_cfg["pred_start"], fold_cfg["pred_end"]
        t0 = time.time()
        print(f"[{fname}] Loading {VOL_DATA_PATH} ...", flush=True)
        df = pd.read_parquet(VOL_DATA_PATH)
        df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
        df["grid_id"] = df["grid_id"].astype(str)
        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

        # Recompute ALL Train-only climatologies / anomalies / fresh-clims strictly on <= tr_end
        tr_df = df.loc[df["issue_date"] <= tr_end]
        drop_clims = [
            "clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr",
            "clim_eco_fresh24_tr", "clim_fresh24_tr", "clim_fresh48_tr", "clim_fresh72_tr",
            "clim_grid_fresh_share_tr",
            "t2m_anom_z", "rh_anom_z", "vpd_anom_z", "fwi_anom_z", "ffmc_anom_z",
            "rain14_ratio_clim", "rain30_ratio_clim",
        ]
        df = df.drop(columns=[c for c in drop_clims if c in df.columns])

        alpha = 30.0
        eco_c = tr_df.groupby(["ecoregion", "month"], as_index=False)[["target_fire_24h", "target_fire_48h", "target_fire_72h"]].mean().rename(
            columns={"target_fire_24h": "clim_eco_fire24_tr", "target_fire_48h": "_e48", "target_fire_72h": "_e72"}
        )
        gm = tr_df.groupby(["grid_id", "month"], as_index=False).agg(_n=("target_fire_24h", "size"), _s24=("target_fire_24h", "sum"), _s48=("target_fire_48h", "sum"), _s72=("target_fire_72h", "sum"), ecoregion=("ecoregion", "first")).merge(eco_c, on=["ecoregion", "month"], how="left")
        gm["clim_fire24_tr"] = ((gm["_s24"] + alpha * gm["clim_eco_fire24_tr"]) / (gm["_n"] + alpha)).astype(np.float32)
        gm["clim_fire48_tr"] = ((gm["_s48"] + alpha * gm["_e48"]) / (gm["_n"] + alpha)).astype(np.float32)
        gm["clim_fire72_tr"] = ((gm["_s72"] + alpha * gm["_e72"]) / (gm["_n"] + alpha)).astype(np.float32)
        df = df.merge(gm[["grid_id", "month", "clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr"]], on=["grid_id", "month"], how="left")
        fb_f = float(tr_df["target_fire_24h"].mean())
        for c in ("clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr"):
            df[c] = df[c].fillna(fb_f).astype(np.float32)

        tr_fr = tr_df.loc[tr_df["fire_self_3d"] == 0]
        eco_fr = tr_fr.groupby(["ecoregion", "month"], as_index=False)[["target_fire_24h", "target_fire_48h", "target_fire_72h"]].mean().rename(
            columns={"target_fire_24h": "clim_eco_fresh24_tr", "target_fire_48h": "_ef48", "target_fire_72h": "_ef72"}
        )
        gm_fr = tr_fr.groupby(["grid_id", "month"], as_index=False).agg(_n=("target_fire_24h", "size"), _s24=("target_fire_24h", "sum"), _s48=("target_fire_48h", "sum"), _s72=("target_fire_72h", "sum"), ecoregion=("ecoregion", "first")).merge(eco_fr, on=["ecoregion", "month"], how="left")
        gm_fr["clim_fresh24_tr"] = ((gm_fr["_s24"] + alpha * gm_fr["clim_eco_fresh24_tr"]) / (gm_fr["_n"] + alpha)).astype(np.float32)
        gm_fr["clim_fresh48_tr"] = ((gm_fr["_s48"] + alpha * gm_fr["_ef48"]) / (gm_fr["_n"] + alpha)).astype(np.float32)
        gm_fr["clim_fresh72_tr"] = ((gm_fr["_s72"] + alpha * gm_fr["_ef72"]) / (gm_fr["_n"] + alpha)).astype(np.float32)
        df = df.merge(gm_fr[["grid_id", "month", "clim_eco_fresh24_tr", "clim_fresh24_tr", "clim_fresh48_tr", "clim_fresh72_tr"]], on=["grid_id", "month"], how="left")
        fb_fr = float(tr_fr["target_fire_24h"].mean())
        for c in ("clim_eco_fresh24_tr", "clim_fresh24_tr", "clim_fresh48_tr", "clim_fresh72_tr"):
            df[c] = df[c].fillna(fb_fr).astype(np.float32)

        tr_p24 = tr_df.loc[tr_df["target_fire_24h"] == 1]
        gl_fs = float((tr_p24["fire_self_3d"] == 0).mean())
        gs = tr_p24.groupby("grid_id")["fire_self_3d"].agg(_np="size", _nf=lambda s: int((s == 0).sum())).reset_index()
        gs["clim_grid_fresh_share_tr"] = ((gs["_nf"] + 15.0 * gl_fs) / (gs["_np"] + 15.0)).astype(np.float32)
        df = df.merge(gs[["grid_id", "clim_grid_fresh_share_tr"]], on="grid_id", how="left")
        df["clim_grid_fresh_share_tr"] = df["clim_grid_fresh_share_tr"].fillna(gl_fs).astype(np.float32)

        for col, zn in [("t2m_max", "t2m_anom_z"), ("rh_min", "rh_anom_z"), ("vpd_max_kpa", "vpd_anom_z"), ("fwi", "fwi_anom_z"), ("ffmc", "ffmc_anom_z")]:
            st = tr_df.groupby(["grid_id", "month"])[col].agg(["mean", "std"]).reset_index().rename(columns={"mean": "_mu", "std": "_sd"})
            df = df.merge(st, on=["grid_id", "month"], how="left")
            mu = df["_mu"].fillna(float(tr_df[col].mean())).to_numpy(dtype=np.float32)
            sd = np.maximum(df["_sd"].fillna(float(max(tr_df[col].std(), 1e-3))).to_numpy(dtype=np.float32), np.float32(1e-3))
            df[zn] = np.clip((df[col].to_numpy(dtype=np.float32) - mu) / sd, -6.0, 6.0).astype(np.float32)
            df = df.drop(columns=["_mu", "_sd"])

        for rc, rn in [("rain_sum_14d", "rain14_ratio_clim"), ("rain_sum_30d", "rain30_ratio_clim")]:
            st = tr_df.groupby(["grid_id", "month"])[rc].mean().reset_index().rename(columns={rc: "_rmu"})
            df = df.merge(st, on=["grid_id", "month"], how="left")
            rmu = df["_rmu"].fillna(float(tr_df[rc].mean())).to_numpy(dtype=np.float32)
            df[rn] = np.clip((df[rc].to_numpy(dtype=np.float32) + 1.0) / (np.maximum(rmu, 0.0) + 1.0), 0.0, 10.0).astype(np.float32)
            df = df.drop(columns=["_rmu"])

        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
        unique_dates = sorted(df["issue_date"].unique().tolist())
        unique_grids = sorted(df["grid_id"].unique().tolist())
        n_t, n_g = len(unique_dates), len(unique_grids)

        # Refresh dependent interaction features
        log_eco_f1 = np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))
        df["fwi_x_vpd_anom"] = (df["fwi"].to_numpy(dtype=np.float32) * df["vpd_anom_z"].to_numpy(dtype=np.float32)).astype(np.float32)
        df["fresh_clim_x_vpd_anom"] = (df["clim_fresh24_tr"].to_numpy(dtype=np.float32) * np.maximum(df["vpd_anom_z"].to_numpy(dtype=np.float32), -2.0)).astype(np.float32)
        df["fresh_clim_x_eco_wave"] = (df["clim_fresh24_tr"].to_numpy(dtype=np.float32) * log_eco_f1).astype(np.float32)
        hot_dry = (df["vpd_anom_z"].to_numpy(dtype=np.float32).reshape(n_t, n_g) > 0.5) & (df["rain_mm"].to_numpy(dtype=np.float32).reshape(n_t, n_g) < 1.0)
        chd = np.zeros((n_t, n_g), dtype=np.float32)
        run = np.zeros(n_g, dtype=np.float32)
        for ti in range(n_t):
            run = np.where(hot_dry[ti], np.minimum(run + 1.0, 60.0), 0.0)
            chd[ti] = run
        df["consecutive_hot_dry_days"] = chd.reshape(-1)

        eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
        eco_map = {e: i for i, e in enumerate(eco_cats)}
        df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)
        feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
        num_cols = [c for c in feature_cols if c != "ecoregion_id"]

        tr_m = (df["issue_date"] <= tr_end).to_numpy()
        es_m = ((df["issue_date"] >= es_st) & (df["issue_date"] <= es_end)).to_numpy()
        pr_m = ((df["issue_date"] >= pr_st) & (df["issue_date"] <= pr_end)).to_numpy()

        X_tr = df.loc[tr_m, feature_cols].copy()
        X_es = df.loc[es_m, feature_cols].copy()
        X_pr = df.loc[pr_m, feature_cols].copy()
        for fr in (X_tr, X_es, X_pr):
            for c in fr.columns:
                fr[c] = fr[c].astype(np.int32 if c == "ecoregion_id" else np.float32)

        cloud_tr = df.loc[tr_m, "cloud_obscured"].to_numpy(dtype=np.int8)
        is_focus_tr = np.isin(df.loc[tr_m, "ecoregion"].astype(str).to_numpy(), list(FOCUS_ECOREGIONS))
        fr_tr = df.loc[tr_m, "fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
        fr_es = X_es["fire_self_3d"].to_numpy() == 0.0
        fr_pr = X_pr["fire_self_3d"].to_numpy() == 0.0

        def sl(p):
            return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5))

        def opt_w(plist, y):
            Z = np.column_stack([sl(p) for p in plist])
            k = Z.shape[1]
            res = minimize(
                lambda w: -float(np.mean(y * np.log(np.clip(expit(Z @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))), 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(expit(Z @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))), 1e-6, 1 - 1e-6)))),
                np.full(k, 1.0 / k), method="SLSQP", bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
            )
            w = np.maximum(res.x, 0.0)
            return w / (w.sum() + 1e-12)

        gbdt_es, gbdt_pr = {}, {}
        for h, tcol in HORIZON_TARGET.items():
            y_tr = df.loc[tr_m, tcol].to_numpy(dtype=np.int32)
            y_es = df.loc[es_m, tcol].to_numpy(dtype=np.int32)
            sw_gl = np.where((y_tr == 0) & (cloud_tr == 1), 0.75, 1.0).astype(np.float32)
            sw_fr = (sw_gl * np.where(is_focus_tr, 1.35, 1.0)).astype(np.float32)

            lm = lgb.LGBMClassifier(n_estimators=1400, learning_rate=0.03, num_leaves=63, min_child_samples=120, subsample=0.80, subsample_freq=1, colsample_bytree=0.60, reg_alpha=2.0, reg_lambda=6.0, random_state=42, n_jobs=8, verbose=-1)
            lm.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=[(X_es, y_es)], callbacks=[lgb.early_stopping(60, verbose=False)])
            xm = xgb.XGBClassifier(n_estimators=1400, learning_rate=0.03, max_depth=7, min_child_weight=25, subsample=0.80, colsample_bytree=0.60, reg_alpha=2.0, reg_lambda=6.0, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=60, random_state=42)
            xm.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=[(X_es, y_es)], verbose=False)
            cm = CatBoostClassifier(iterations=1400, learning_rate=0.04, depth=6, l2_leaf_reg=8.0, eval_metric="Logloss", task_type="GPU", random_seed=42, verbose=False)
            cm.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=(X_es, y_es), early_stopping_rounds=60, verbose=False)

            lf = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.03, num_leaves=47, min_child_samples=150, subsample=0.80, subsample_freq=1, colsample_bytree=0.60, reg_alpha=2.5, reg_lambda=8.0, random_state=43, n_jobs=8, verbose=-1)
            lf.fit(X_tr.loc[fr_tr], y_tr[fr_tr], sample_weight=sw_fr[fr_tr], eval_set=[(X_es.loc[fr_es], y_es[fr_es])], callbacks=[lgb.early_stopping(50, verbose=False)])
            cf = CatBoostClassifier(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=10.0, eval_metric="Logloss", task_type="GPU", random_seed=43, verbose=False)
            cf.fit(X_tr.loc[fr_tr], y_tr[fr_tr], sample_weight=sw_fr[fr_tr], eval_set=(X_es.loc[fr_es], y_es[fr_es]), early_stopping_rounds=50, verbose=False)

            wg = opt_w([lm.predict_proba(X_es)[:, 1], xm.predict_proba(X_es)[:, 1], cm.predict_proba(X_es)[:, 1]], y_es)
            p_es_g = expit(wg[0] * sl(lm.predict_proba(X_es)[:, 1]) + wg[1] * sl(xm.predict_proba(X_es)[:, 1]) + wg[2] * sl(cm.predict_proba(X_es)[:, 1]))
            p_pr_g = expit(wg[0] * sl(lm.predict_proba(X_pr)[:, 1]) + wg[1] * sl(xm.predict_proba(X_pr)[:, 1]) + wg[2] * sl(cm.predict_proba(X_pr)[:, 1]))

            wf = opt_w([p_es_g[fr_es], lf.predict_proba(X_es.loc[fr_es])[:, 1], cf.predict_proba(X_es.loc[fr_es])[:, 1]], y_es[fr_es])
            p_es_sp = p_es_g.copy()
            p_pr_sp = p_pr_g.copy()
            p_es_sp[fr_es] = expit(wf[0] * sl(p_es_g[fr_es]) + wf[1] * sl(lf.predict_proba(X_es.loc[fr_es])[:, 1]) + wf[2] * sl(cf.predict_proba(X_es.loc[fr_es])[:, 1]))
            p_pr_sp[fr_pr] = expit(wf[0] * sl(p_pr_g[fr_pr]) + wf[1] * sl(lf.predict_proba(X_pr.loc[fr_pr])[:, 1]) + wf[2] * sl(cf.predict_proba(X_pr.loc[fr_pr])[:, 1]))
            gbdt_es[h] = p_es_sp.astype(np.float32)
            gbdt_pr[h] = p_pr_sp.astype(np.float32)
            print(f"  [{fname} GBDT+Fresh {h}] es_pr={average_precision_score(y_es, p_es_sp):.5f}", flush=True)

        # ---- WildfireSTGNN (2D Graph + Dilated Temporal) ----
        coords = [(round(int(g.split("_")[2]) / 100.0, 2), round(int(g.split("_")[3]) / 100.0, 2)) for g in unique_grids]
        c2i = {c: i for i, c in enumerate(coords)}
        A1 = np.zeros((n_g, n_g), dtype=np.float32)
        A2 = np.zeros((n_g, n_g), dtype=np.float32)
        for i, (la, lo) in enumerate(coords):
            for dl in range(-2, 3):
                for do in range(-2, 3):
                    if dl == 0 and do == 0:
                        continue
                    j = c2i.get((round(la + dl * 0.25, 2), round(lo + do * 0.25, 2)))
                    if j is None:
                        continue
                    if max(abs(dl), abs(do)) == 1:
                        A1[i, j] = 1.0
                    else:
                        A2[i, j] = 1.0
        A1 /= np.maximum(A1.sum(axis=1, keepdims=True), 1.0)
        A2 /= np.maximum(A2.sum(axis=1, keepdims=True), 1.0)
        en = np.asarray(df.iloc[:n_g]["ecoregion"].astype(str).tolist())
        Ep = (en[:, None] == en[None, :]).astype(np.float32)
        np.fill_diagonal(Ep, 0.0)
        Ep /= np.maximum(Ep.sum(axis=1, keepdims=True), 1.0)

        X_full = df[num_cols].to_numpy(dtype=np.float32).reshape(n_t, n_g, len(num_cols))
        Y_full = np.stack([df[HORIZON_TARGET[h]].to_numpy(dtype=np.float32).reshape(n_t, n_g) for h in ("24h", "48h", "72h")], axis=-1)
        cl_2d = df["cloud_obscured"].to_numpy(dtype=np.float32).reshape(n_t, n_g)
        fr_2d = (df["fire_self_3d"].to_numpy(dtype=np.float32).reshape(n_t, n_g) == 0.0).astype(np.float32)
        dates_arr = np.array(unique_dates)
        eco_ids_g = df.iloc[:n_g]["ecoregion_id"].to_numpy(dtype=np.int64)
        foc_g = np.array([1.0 if e in FOCUS_ECOREGIONS else 0.0 for e in en], dtype=np.float32)

        t_tr_b = dates_arr <= tr_end
        mu = X_full[t_tr_b].reshape(-1, len(num_cols)).mean(axis=0)
        sd = np.maximum(X_full[t_tr_b].reshape(-1, len(num_cols)).std(axis=0), 1e-4)
        X_std = np.clip((X_full - mu) / sd, -8.0, 8.0).astype(np.float32)

        seq_len = 14
        t_tr_i = np.flatnonzero(t_tr_b & (np.arange(n_t) >= seq_len - 1))
        t_es_i = np.flatnonzero((dates_arr >= es_st) & (dates_arr <= es_end))
        t_pr_i = np.flatnonzero((dates_arr >= pr_st) & (dates_arr <= pr_end))

        class DayDS(Dataset):
            def __init__(self, idx):
                self.idx = idx
            def __len__(self):
                return len(self.idx)
            def __getitem__(self, i):
                ti = int(self.idx[i])
                return X_std[ti - seq_len + 1 : ti + 1], Y_full[ti], cl_2d[ti], fr_2d[ti]

        class SpatialMix(nn.Module):
            def __init__(self, d, dr=0.30):
                super().__init__()
                self.p = nn.Linear(d * 4, d)
                self.n = nn.LayerNorm(d)
                self.dr = nn.Dropout(dr)
            def forward(self, h, a1, a2, ep):
                return h + self.dr(F.gelu(self.n(self.p(torch.cat([h, torch.einsum("ij,bljh->blih", a1, h), torch.einsum("ij,bljh->blih", a2, h), torch.einsum("ij,bljh->blih", ep, h)], dim=-1)))))

        class TempBlock(nn.Module):
            def __init__(self, d, dil, dr=0.30):
                super().__init__()
                self.pad = 2 * dil
                self.c = nn.Conv1d(d, d, 3, dilation=dil)
                self.b = nn.BatchNorm1d(d)
                self.dr = nn.Dropout(dr)
            def forward(self, h):
                bs, l, n, d = h.shape
                y = self.dr(F.gelu(self.b(self.c(F.pad(h.permute(0, 2, 3, 1).reshape(bs * n, d, l), (self.pad, 0))))))
                return h + y.reshape(bs, n, d, l).permute(0, 3, 1, 2)

        class STGNN(nn.Module):
            def __init__(self, in_f, n_eco, d=96, dr=0.30):
                super().__init__()
                self.ee = nn.Embedding(n_eco, 8)
                self.ip = nn.Sequential(nn.Linear(in_f, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dr * 0.5))
                self.sp1, self.t1a, self.t1b = SpatialMix(d, dr), TempBlock(d, 1, dr), TempBlock(d, 2, dr)
                self.sp2, self.t2 = SpatialMix(d, dr), TempBlock(d, 4, dr)
                self.hd = nn.Sequential(nn.Linear(d * 2 + 8, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dr), nn.Linear(d, 3))
            def forward(self, x, a1, a2, ep, ei):
                h = self.t1b(self.t1a(self.sp1(self.ip(x), a1, a2, ep)))
                hl = self.t2(self.sp2(h, a1, a2, ep))[:, -1]
                eb = self.ee(ei).unsqueeze(0).expand(hl.size(0), -1, -1)
                return self.hd(torch.cat([hl, h[:, -3:].mean(dim=1), eb], dim=-1))

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        a1_t, a2_t, ep_t = torch.from_numpy(A1).to(dev), torch.from_numpy(A2).to(dev), torch.from_numpy(Ep).to(dev)
        ei_t, ft = torch.from_numpy(eco_ids_g).to(dev), torch.from_numpy(foc_g).to(dev).view(1, n_g, 1)

        torch.manual_seed(42)
        model = STGNN(len(num_cols), len(eco_cats)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
        epochs = 18
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        tr_dl = DataLoader(DayDS(t_tr_i), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
        es_dl = DataLoader(DayDS(t_es_i), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)
        pr_dl = DataLoader(DayDS(t_pr_i), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)

        @torch.no_grad()
        def ev(dl):
            model.eval()
            ps, ys = [], []
            for xb, yb, _, _ in dl:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    ps.append(torch.sigmoid(model(xb.to(dev), a1_t, a2_t, ep_t, ei_t)).float().cpu().numpy().reshape(-1, 3))
                ys.append(yb.numpy().reshape(-1, 3))
            return np.concatenate(ps), np.concatenate(ys)

        best_ap, best_st, stale = -1.0, None, 0
        for ep in range(1, epochs + 1):
            model.train()
            for xb, yb, cb, fb in tr_dl:
                xb, yb = xb.to(dev), yb.to(dev)
                cb, fb = cb.to(dev).unsqueeze(-1), fb.to(dev).unsqueeze(-1)
                w = torch.where((yb == 0) & (cb == 1), torch.full_like(yb, 0.75), torch.ones_like(yb))
                w = torch.where((yb == 1) & (fb == 1), w * 1.20, w) * (1.0 + 0.30 * ft)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    loss = (F.binary_cross_entropy_with_logits(model(xb, a1_t, a2_t, ep_t, ei_t), yb, reduction="none") * w).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            pe, ye = ev(es_dl)
            m_ap = float(np.mean([average_precision_score(ye[:, j], pe[:, j]) for j in range(3)]))
            if m_ap > best_ap:
                best_ap = m_ap
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= 5:
                    break
        model.load_state_dict(best_st)
        pe_s, ye_s = ev(es_dl)
        pp_s, yp_s = ev(pr_dl)

        out_df = df.loc[pr_m, ["grid_id", "issue_date"]].copy().reset_index(drop=True)
        out_df["oof_fold"] = fname
        fm: dict[str, Any] = {}
        for j, h in enumerate(("24h", "48h", "72h")):
            tcol = HORIZON_TARGET[h]
            y_es = df.loc[es_m, tcol].to_numpy(dtype=np.int32)
            y_pr = df.loc[pr_m, tcol].to_numpy(dtype=np.int32)
            wh = opt_w([gbdt_es[h], pe_s[:, j]], y_es)
            z_es = wh[0] * sl(gbdt_es[h]) + wh[1] * sl(pe_s[:, j])
            z_pr = wh[0] * sl(gbdt_pr[h]) + wh[1] * sl(pp_s[:, j])
            lr = LogisticRegression(C=10.0)
            lr.fit(z_es.reshape(-1, 1), y_es)
            pc = np.clip(lr.predict_proba(z_pr.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
            out_df[f"weather_risk_{h}"] = pc
            fm[h] = {
                "gbdt_pr": round(float(average_precision_score(y_pr, gbdt_pr[h])), 5),
                "stgnn_pr": round(float(average_precision_score(y_pr, pp_s[:, j])), 5),
                "hybrid_pr": round(float(average_precision_score(y_pr, pc)), 5),
                "hybrid_roc": round(float(roc_auc_score(y_pr, pc)), 5),
                "hybrid_brier": round(float(brier_score_loss(y_pr, pc)), 5),
                "w": [round(float(x), 4) for x in wh],
            }
            print(f"  [{fname} Hybrid {h}] PR={fm[h]['hybrid_pr']:.5f} (GBDT={fm[h]['gbdt_pr']:.5f}, STGNN={fm[h]['stgnn_pr']:.5f})", flush=True)

        buf = io.BytesIO()
        out_df.to_parquet(buf, index=False, compression="zstd")
        return {"name": fname, "rows": int(len(out_df)), "metrics": fm, "elapsed_s": round(time.time() - t0, 1), "parquet_bytes": buf.getvalue()}


def main() -> None:
    t0 = time.time()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    assert SUPER_NPZ_PATH.exists(), f"Missing {SUPER_NPZ_PATH}!"
    folds = [
        {"name": "fold1_2022h2_2023h1", "train_end": "2021-12-31", "es_start": "2022-01-01", "es_end": "2022-06-30", "pred_start": "2022-07-01", "pred_end": "2023-06-30"},
        {"name": "fold2_2023h2_2024h1", "train_end": "2022-12-31", "es_start": "2023-01-01", "es_end": "2023-06-30", "pred_start": "2023-07-01", "pred_end": "2024-06-30"},
        {"name": "fold3_2024h2_2025h1", "train_end": "2023-12-31", "es_start": "2024-01-01", "es_end": "2024-06-30", "pred_start": "2024-07-01", "pred_end": "2025-06-30"},
    ]
    parts: list[pd.DataFrame] = []
    meta: dict[str, Any] = {"folds": {}}
    with app.run():
        for res in run_stage04_v3_oof_fold.map(folds):
            parts.append(pd.read_parquet(io.BytesIO(res["parquet_bytes"])))
            meta["folds"][res["name"]] = {"rows": res["rows"], "metrics": res["metrics"], "elapsed_s": res["elapsed_s"]}
            print(f"  Received {res['name']}: {res['rows']:,} rows ({res['elapsed_s']}s)")

    sh = np.load(SUPER_NPZ_PATH, allow_pickle=True)
    td = sh["test_issue_date"].astype(str)
    m4 = td >= "2025-07-01"
    parts.append(pd.DataFrame({
        "grid_id": sh["test_grid_id"].astype(str)[m4],
        "issue_date": td[m4],
        "oof_fold": "fold4_2025h2_2026",
        "weather_risk_24h": sh["test_24h"][m4].astype(np.float32),
        "weather_risk_48h": sh["test_48h"][m4].astype(np.float32),
        "weather_risk_72h": sh["test_72h"][m4].astype(np.float32),
    }))
    oof = pd.concat(parts, ignore_index=True).sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert int(oof.isna().sum().sum()) == 0
    oof.to_parquet(OOF_OUT_PATH, index=False)
    meta["total_rows"] = int(len(oof))
    meta["elapsed_total_s"] = round(time.time() - t0, 1)
    OOF_META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 04 v3 OOF] Saved {len(oof):,} rows -> {OOF_OUT_PATH} ({meta['elapsed_total_s']}s)")


if __name__ == "__main__":
    main()
