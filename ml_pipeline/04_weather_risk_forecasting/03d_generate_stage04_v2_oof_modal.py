"""Step 3d (Stage 04 v2 — Modal L4 GPU): Strictly Causal Expanding-Window OOF Predictions
for Stage 05 v2 (eliminates stacking overlap leakage completely!).

Reuses `weather_forecast_grid_features_v2.parquet` already stored on Modal Volume
`wildfire-stage04-v2-data`. Runs 3 causal OOF folds in parallel on L4 GPUs:
  - fold1: train <= 2021-12-31, es = 2022 H1, predict 2022-07-01..2023-06-30
  - fold2: train <= 2022-12-31, es = 2023 H1, predict 2023-07-01..2024-06-30
  - fold3: train <= 2023-12-31, es = 2024 H1, predict 2024-07-01..2025-06-30
Then stitches with Fold 4 (`2025-07-01..2026-11-13`) from `stage04_v2_hybrid_preds.npz`
produced by `04_benchmark_stage04_v2.py` (smooth Platt calibration locked!).

Run (outside sandbox for Modal auth):
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03d_generate_stage04_v2_oof_modal.py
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
LOCAL_MODEL_DIR = PROJECT_ROOT / "models" / "weather_risk_v2"
HYBRID_NPZ_PATH = LOCAL_MODEL_DIR / "stage04_v2_hybrid_preds.npz"
OOF_OUT_PATH = LOCAL_MODEL_DIR / "stage04_v2_oof_2022h2_2026.parquet"
OOF_META_PATH = LOCAL_MODEL_DIR / "stage04_v2_oof_meta.json"

VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v2.parquet"

HORIZON_TARGET = {
    "24h": "target_fire_24h",
    "48h": "target_fire_48h",
    "72h": "target_fire_72h",
}

NON_FEATURE_COLS = {
    "grid_id",
    "issue_date",
    "year",
    "ecoregion",
    "target_fire_24h",
    "target_fire_48h",
    "target_fire_72h",
}

try:
    import modal

    app = modal.App("wildfire-stage04-v2-oof")
    vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=False)
except ImportError:
    modal, app, vol = None, None, None


if app is not None:
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1")
        .pip_install(
            "numpy",
            "pandas",
            "pyarrow",
            "scikit-learn",
            "scipy",
            "lightgbm",
            "xgboost",
            "catboost",
            "torch",
        )
    )

    @app.function(image=_IMAGE, gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
    def run_stage04_oof_fold(fold_cfg: dict[str, str]) -> dict[str, Any]:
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
        tr_end = fold_cfg["train_end"]
        es_st = fold_cfg["es_start"]
        es_end = fold_cfg["es_end"]
        pr_st = fold_cfg["pred_start"]
        pr_end = fold_cfg["pred_end"]

        t0 = time.time()
        print(f"[{fname}] Loading {VOL_DATA_PATH} ...", flush=True)
        df = pd.read_parquet(VOL_DATA_PATH)
        df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
        df["grid_id"] = df["grid_id"].astype(str)
        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

        # Recompute all 11 train-only climatology/anomaly features strictly on issue_date <= tr_end
        print(f"[{fname}] Recomputing train-only climatologies/anomalies on <= {tr_end} ...", flush=True)
        tr_clim_mask = df["issue_date"] <= tr_end
        tr_df = df.loc[tr_clim_mask]

        alpha = 30.0
        eco_clim = (
            tr_df.groupby(["ecoregion", "month"], as_index=False)[["target_fire_24h", "target_fire_48h", "target_fire_72h"]]
            .mean()
            .rename(columns={"target_fire_24h": "clim_eco_fire24_tr", "target_fire_48h": "_eco48", "target_fire_72h": "_eco72"})
        )
        gm_fire = (
            tr_df.groupby(["grid_id", "month"], as_index=False)
            .agg(
                _n=("target_fire_24h", "size"),
                _s24=("target_fire_24h", "sum"),
                _s48=("target_fire_48h", "sum"),
                _s72=("target_fire_72h", "sum"),
                ecoregion=("ecoregion", "first"),
            )
        )
        gm_fire = gm_fire.merge(eco_clim, on=["ecoregion", "month"], how="left")
        gm_fire["clim_fire24_tr"] = ((gm_fire["_s24"] + alpha * gm_fire["clim_eco_fire24_tr"]) / (gm_fire["_n"] + alpha)).astype(np.float32)
        gm_fire["clim_fire48_tr"] = ((gm_fire["_s48"] + alpha * gm_fire["_eco48"]) / (gm_fire["_n"] + alpha)).astype(np.float32)
        gm_fire["clim_fire72_tr"] = ((gm_fire["_s72"] + alpha * gm_fire["_eco72"]) / (gm_fire["_n"] + alpha)).astype(np.float32)

        drop_clims = [
            "clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr",
            "t2m_anom_z", "rh_anom_z", "vpd_anom_z", "fwi_anom_z", "ffmc_anom_z",
            "rain14_ratio_clim", "rain30_ratio_clim",
        ]
        df = df.drop(columns=[c for c in drop_clims if c in df.columns])
        df = df.merge(
            gm_fire[["grid_id", "month", "clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr"]],
            on=["grid_id", "month"],
            how="left",
        )
        fb_fire = float(tr_df["target_fire_24h"].mean())
        for c in ("clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr"):
            df[c] = df[c].fillna(fb_fire).astype(np.float32)

        for col, z_name in [
            ("t2m_max", "t2m_anom_z"),
            ("rh_min", "rh_anom_z"),
            ("vpd_max_kpa", "vpd_anom_z"),
            ("fwi", "fwi_anom_z"),
            ("ffmc", "ffmc_anom_z"),
        ]:
            st = tr_df.groupby(["grid_id", "month"])[col].agg(["mean", "std"]).reset_index().rename(columns={"mean": "_mu", "std": "_sd"})
            df = df.merge(st, on=["grid_id", "month"], how="left")
            mu = df["_mu"].fillna(float(tr_df[col].mean())).to_numpy(dtype=np.float32)
            sd = np.maximum(df["_sd"].fillna(float(max(tr_df[col].std(), 1e-3))).to_numpy(dtype=np.float32), np.float32(1e-3))
            df[z_name] = np.clip((df[col].to_numpy(dtype=np.float32) - mu) / sd, -6.0, 6.0).astype(np.float32)
            df = df.drop(columns=["_mu", "_sd"])

        for rcol, rname in [("rain_sum_14d", "rain14_ratio_clim"), ("rain_sum_30d", "rain30_ratio_clim")]:
            st = tr_df.groupby(["grid_id", "month"])[rcol].mean().reset_index().rename(columns={rcol: "_rmu"})
            df = df.merge(st, on=["grid_id", "month"], how="left")
            rmu = df["_rmu"].fillna(float(tr_df[rcol].mean())).to_numpy(dtype=np.float32)
            df[rname] = np.clip((df[rcol].to_numpy(dtype=np.float32) + 1.0) / (np.maximum(rmu, 0.0) + 1.0), 0.0, 10.0).astype(np.float32)
            df = df.drop(columns=["_rmu"])

        # Re-sort strictly dense (T, 460) and refresh dependent vpd_anom_z features
        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
        unique_dates = sorted(df["issue_date"].unique().tolist())
        unique_grids = sorted(df["grid_id"].unique().tolist())
        n_t, n_g = len(unique_dates), len(unique_grids)
        assert n_g == 460 and len(df) == n_t * n_g

        hot_dry_2d = (df["vpd_anom_z"].to_numpy(dtype=np.float32).reshape(n_t, n_g) > 0.5) & (
            df["rain_mm"].to_numpy(dtype=np.float32).reshape(n_t, n_g) < 1.0
        )
        chd = np.zeros((n_t, n_g), dtype=np.float32)
        run = np.zeros(n_g, dtype=np.float32)
        for ti in range(n_t):
            run = np.where(hot_dry_2d[ti], np.minimum(run + 1.0, 60.0), 0.0)
            chd[ti] = run
        df["consecutive_hot_dry_days"] = chd.reshape(-1)
        df["fwi_x_vpd_anom"] = (df["fwi"].to_numpy(dtype=np.float32) * df["vpd_anom_z"].to_numpy(dtype=np.float32)).astype(np.float32)

        eco_categories = sorted(df["ecoregion"].astype(str).unique().tolist())
        eco_map = {name: idx for idx, name in enumerate(eco_categories)}
        df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)
        feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
        num_cols = [c for c in feature_cols if c != "ecoregion_id"]

        tr_mask = (df["issue_date"] <= tr_end).to_numpy()
        es_mask = ((df["issue_date"] >= es_st) & (df["issue_date"] <= es_end)).to_numpy()
        pr_mask = ((df["issue_date"] >= pr_st) & (df["issue_date"] <= pr_end)).to_numpy()

        X_tr = df.loc[tr_mask, feature_cols].copy()
        X_es = df.loc[es_mask, feature_cols].copy()
        X_pr = df.loc[pr_mask, feature_cols].copy()
        for fr in (X_tr, X_es, X_pr):
            for c in fr.columns:
                fr[c] = fr[c].astype(np.int32 if c == "ecoregion_id" else np.float32)

        cloud_tr = df.loc[tr_mask, "cloud_obscured"].to_numpy(dtype=np.int8)
        fresh_tr = df.loc[tr_mask, "fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
        fresh_es = X_es["fire_self_3d"].to_numpy() == 0.0
        fresh_pr = X_pr["fire_self_3d"].to_numpy() == 0.0

        def safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
            return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))

        def opt_weights(preds_es: list[np.ndarray], y_es: np.ndarray) -> np.ndarray:
            Z = np.column_stack([safe_logit(p) for p in preds_es])
            k = Z.shape[1]

            def loss_fn(w: np.ndarray) -> float:
                w = np.maximum(w, 0.0)
                w = w / (w.sum() + 1e-12)
                p = np.clip(expit(Z @ w), 1e-6, 1.0 - 1e-6)
                return -float(np.mean(y_es * np.log(p) + (1.0 - y_es) * np.log(1.0 - p)))

            res = minimize(
                loss_fn,
                np.full(k, 1.0 / k),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * k,
                constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
            )
            w = np.maximum(res.x, 0.0)
            return w / (w.sum() + 1e-12)

        # ---- 1. Train GBDT (LGBM + XGB-CUDA + CatBoost-GPU + LGBM-Ign) per horizon ----
        gbdt_es: dict[str, np.ndarray] = {}
        gbdt_pr: dict[str, np.ndarray] = {}
        for h, tcol in HORIZON_TARGET.items():
            th0 = time.time()
            y_tr = df.loc[tr_mask, tcol].to_numpy(dtype=np.int32)
            y_es = df.loc[es_mask, tcol].to_numpy(dtype=np.int32)
            sw_tr = np.where((y_tr == 0) & (cloud_tr == 1), 0.75, 1.0).astype(np.float32)

            lgb_m = lgb.LGBMClassifier(
                n_estimators=1400, learning_rate=0.03, num_leaves=63, min_child_samples=120,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.65,
                reg_alpha=1.5, reg_lambda=5.0, random_state=42, n_jobs=8, verbose=-1,
            )
            lgb_m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_es, y_es)], callbacks=[lgb.early_stopping(60, verbose=False)])

            xgb_m = xgb.XGBClassifier(
                n_estimators=1400, learning_rate=0.03, max_depth=7, min_child_weight=25,
                subsample=0.80, colsample_bytree=0.65, reg_alpha=1.5, reg_lambda=5.0,
                tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=60, random_state=42,
            )
            xgb_m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_es, y_es)], verbose=False)

            cat_m = CatBoostClassifier(
                iterations=1400, learning_rate=0.04, depth=6, l2_leaf_reg=8.0,
                eval_metric="Logloss", task_type="GPU", random_seed=42, verbose=False,
            )
            cat_m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=(X_es, y_es), early_stopping_rounds=60, verbose=False)

            ign_m = lgb.LGBMClassifier(
                n_estimators=1000, learning_rate=0.03, num_leaves=47, min_child_samples=150,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.65,
                reg_alpha=2.0, reg_lambda=6.0, random_state=42, n_jobs=8, verbose=-1,
            )
            ign_m.fit(
                X_tr.loc[fresh_tr], y_tr[fresh_tr], sample_weight=sw_tr[fresh_tr],
                eval_set=[(X_es.loc[fresh_es], y_es[fresh_es])], callbacks=[lgb.early_stopping(50, verbose=False)],
            )

            p_es_l = lgb_m.predict_proba(X_es)[:, 1]
            p_es_x = xgb_m.predict_proba(X_es)[:, 1]
            p_es_c = cat_m.predict_proba(X_es)[:, 1]
            p_es_i = ign_m.predict_proba(X_es)[:, 1]
            wg = opt_weights([p_es_l, p_es_x, p_es_c], y_es)
            p_es_g = expit(wg[0] * safe_logit(p_es_l) + wg[1] * safe_logit(p_es_x) + wg[2] * safe_logit(p_es_c))
            wi = opt_weights([p_es_g[fresh_es], p_es_i[fresh_es]], y_es[fresh_es])
            p_es_gi = p_es_g.copy()
            p_es_gi[fresh_es] = expit(wi[0] * safe_logit(p_es_g[fresh_es]) + wi[1] * safe_logit(p_es_i[fresh_es]))

            p_pr_l = lgb_m.predict_proba(X_pr)[:, 1]
            p_pr_x = xgb_m.predict_proba(X_pr)[:, 1]
            p_pr_c = cat_m.predict_proba(X_pr)[:, 1]
            p_pr_i = ign_m.predict_proba(X_pr)[:, 1]
            p_pr_g = expit(wg[0] * safe_logit(p_pr_l) + wg[1] * safe_logit(p_pr_x) + wg[2] * safe_logit(p_pr_c))
            p_pr_gi = p_pr_g.copy()
            p_pr_gi[fresh_pr] = expit(wi[0] * safe_logit(p_pr_g[fresh_pr]) + wi[1] * safe_logit(p_pr_i[fresh_pr]))

            gbdt_es[h] = p_es_gi.astype(np.float32)
            gbdt_pr[h] = p_pr_gi.astype(np.float32)
            print(f"  [{fname} GBDT {h}] es_pr={average_precision_score(y_es, p_es_gi):.5f} ({time.time()-th0:.1f}s)", flush=True)

        # ---- 2. Train Regularized PyTorch Spatio-Temporal TCN (L=14, no grid emb) ----
        class CausalConvBlock(nn.Module):
            def __init__(self, channels: int, k: int = 3, dilation: int = 1, dropout: float = 0.35) -> None:
                super().__init__()
                self.pad = (k - 1) * dilation
                self.c1 = nn.Conv1d(channels, channels, k, dilation=dilation)
                self.b1 = nn.BatchNorm1d(channels)
                self.c2 = nn.Conv1d(channels, channels, k, dilation=dilation)
                self.b2 = nn.BatchNorm1d(channels)
                self.drop = nn.Dropout(dropout)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.drop(F.gelu(self.b1(self.c1(F.pad(x, (self.pad, 0))))))
                h = self.drop(F.gelu(self.b2(self.c2(F.pad(h, (self.pad, 0))))))
                return x + h

        class TCNModel(nn.Module):
            def __init__(self, in_f: int, n_eco: int, hidden: int = 96, dropout: float = 0.35) -> None:
                super().__init__()
                self.eco_emb = nn.Embedding(n_eco, 4)
                self.in_proj = nn.Sequential(nn.Linear(in_f, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout * 0.5))
                self.tcn = nn.Sequential(
                    CausalConvBlock(hidden, 3, 1, dropout),
                    CausalConvBlock(hidden, 3, 2, dropout),
                    CausalConvBlock(hidden, 3, 4, dropout),
                )
                self.head = nn.Sequential(nn.Linear(hidden + 4, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 3))

            def forward(self, x: torch.Tensor, eco: torch.Tensor) -> torch.Tensor:
                h = self.in_proj(x).transpose(1, 2)
                h = self.tcn(h)[:, :, -1]
                return self.head(torch.cat([h, self.eco_emb(eco)], dim=-1))

        class PanelSeqDS(Dataset):
            def __init__(self, X_mat: np.ndarray, Y_mat: np.ndarray, eco_id: np.ndarray, t_idx: np.ndarray, seq_len: int = 14) -> None:
                self.X, self.Y, self.eco, self.seq_len = X_mat, Y_mat, eco_id, seq_len
                self.t_idx = t_idx
                self.n_g = X_mat.shape[1]

            def __len__(self) -> int:
                return len(self.t_idx) * self.n_g

            def __getitem__(self, idx: int):
                ti = int(self.t_idx[idx // self.n_g])
                gi = idx % self.n_g
                return self.X[ti - self.seq_len + 1 : ti + 1, gi, :], self.eco[gi], self.Y[ti, gi, :]

        seq_len = 14
        X_full = df[num_cols].to_numpy(dtype=np.float32).reshape(n_t, n_g, len(num_cols))
        Y_full = np.stack([df[HORIZON_TARGET[h]].to_numpy(dtype=np.float32).reshape(n_t, n_g) for h in ("24h", "48h", "72h")], axis=-1)
        eco_ids = df.iloc[:n_g]["ecoregion_id"].to_numpy(dtype=np.int64)
        dates_arr = np.array(unique_dates)

        t_tr_mask = dates_arr <= tr_end
        mu = X_full[t_tr_mask].reshape(-1, len(num_cols)).mean(axis=0)
        sd = np.maximum(X_full[t_tr_mask].reshape(-1, len(num_cols)).std(axis=0), 1e-4)
        X_std = np.clip((X_full - mu) / sd, -8.0, 8.0).astype(np.float32)

        t_tr_idx = np.flatnonzero((dates_arr <= tr_end) & (np.arange(n_t) >= seq_len - 1))
        t_es_idx = np.flatnonzero((dates_arr >= es_st) & (dates_arr <= es_end))
        t_pr_idx = np.flatnonzero((dates_arr >= pr_st) & (dates_arr <= pr_end))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42)
        np.random.seed(42)
        model = TCNModel(len(num_cols), len(eco_categories), hidden=96, dropout=0.35).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-2)
        epochs = 16
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.BCEWithLogitsLoss()

        tr_dl = DataLoader(PanelSeqDS(X_std, Y_full, eco_ids, t_tr_idx, seq_len), batch_size=2048, shuffle=True, num_workers=2, pin_memory=True)
        es_dl = DataLoader(PanelSeqDS(X_std, Y_full, eco_ids, t_es_idx, seq_len), batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)
        pr_dl = DataLoader(PanelSeqDS(X_std, Y_full, eco_ids, t_pr_idx, seq_len), batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)

        @torch.no_grad()
        def eval_dl(dl: DataLoader) -> tuple[np.ndarray, np.ndarray]:
            model.eval()
            ps, ys = [], []
            for xb, eb, yb in dl:
                xb, eb = xb.to(device, non_blocking=True), eb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(xb, eb)
                ps.append(torch.sigmoid(logits).float().cpu().numpy())
                ys.append(yb.numpy())
            return np.concatenate(ps, axis=0), np.concatenate(ys, axis=0)

        best_val = -1.0
        best_state = None
        stale = 0
        for ep in range(1, epochs + 1):
            model.train()
            for xb, eb, yb in tr_dl:
                xb, eb, yb = xb.to(device, non_blocking=True), eb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = crit(model(xb, eb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            p_es_t, y_es_t = eval_dl(es_dl)
            m_ap = float(np.mean([average_precision_score(y_es_t[:, j], p_es_t[:, j]) for j in range(3)]))
            if m_ap > best_val:
                best_val = m_ap
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 4:
                print(f"  [{fname} TCN] early stop ep={ep} best_es_mean_pr={best_val:.5f}", flush=True)
                break
        model.load_state_dict(best_state)
        p_es_tcn, y_es_tcn = eval_dl(es_dl)
        p_pr_tcn, y_pr_tcn = eval_dl(pr_dl)

        # ---- 3. Hybrid logit blend + smooth Platt calibration strictly on es ----
        out_df = df.loc[pr_mask, ["grid_id", "issue_date"]].copy().reset_index(drop=True)
        out_df["oof_fold"] = fname
        fold_metrics: dict[str, Any] = {}
        for j, h in enumerate(("24h", "48h", "72h")):
            tcol = HORIZON_TARGET[h]
            y_es = df.loc[es_mask, tcol].to_numpy(dtype=np.int32)
            y_pr = df.loc[pr_mask, tcol].to_numpy(dtype=np.int32)
            wh = opt_weights([gbdt_es[h], p_es_tcn[:, j]], y_es)
            z_es = wh[0] * safe_logit(gbdt_es[h]) + wh[1] * safe_logit(p_es_tcn[:, j])
            z_pr = wh[0] * safe_logit(gbdt_pr[h]) + wh[1] * safe_logit(p_pr_tcn[:, j])

            lr = LogisticRegression(C=10.0)
            lr.fit(z_es.reshape(-1, 1), y_es)
            p_pr_cal = np.clip(lr.predict_proba(z_pr.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
            out_df[f"weather_risk_{h}"] = p_pr_cal
            fold_metrics[h] = {
                "gbdt_pr_auc": round(float(average_precision_score(y_pr, gbdt_pr[h])), 5),
                "tcn_pr_auc": round(float(average_precision_score(y_pr, p_pr_tcn[:, j])), 5),
                "hybrid_pr_auc": round(float(average_precision_score(y_pr, p_pr_cal)), 5),
                "hybrid_roc_auc": round(float(roc_auc_score(y_pr, p_pr_cal)), 5),
                "hybrid_brier": round(float(brier_score_loss(y_pr, p_pr_cal)), 5),
                "weights_hybrid": [round(float(x), 4) for x in wh],
            }
            print(f"  [{fname} Hybrid {h}] PR={fold_metrics[h]['hybrid_pr_auc']:.5f} (GBDT={fold_metrics[h]['gbdt_pr_auc']:.5f}, TCN={fold_metrics[h]['tcn_pr_auc']:.5f}, w={fold_metrics[h]['weights_hybrid']})", flush=True)

        buf = io.BytesIO()
        out_df.to_parquet(buf, index=False, compression="zstd")
        return {"name": fname, "rows": int(len(out_df)), "metrics": fold_metrics, "elapsed_s": round(time.time() - t0, 1), "parquet_bytes": buf.getvalue()}


def main() -> None:
    t0 = time.time()
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    assert HYBRID_NPZ_PATH.exists(), f"Missing {HYBRID_NPZ_PATH}! Run 04_benchmark_stage04_v2.py first."

    folds = [
        {"name": "fold1_2022h2_2023h1", "train_end": "2021-12-31", "es_start": "2022-01-01", "es_end": "2022-06-30", "pred_start": "2022-07-01", "pred_end": "2023-06-30"},
        {"name": "fold2_2023h2_2024h1", "train_end": "2022-12-31", "es_start": "2023-01-01", "es_end": "2023-06-30", "pred_start": "2023-07-01", "pred_end": "2024-06-30"},
        {"name": "fold3_2024h2_2025h1", "train_end": "2023-12-31", "es_start": "2024-01-01", "es_end": "2024-06-30", "pred_start": "2024-07-01", "pred_end": "2025-06-30"},
    ]
    print(f"[Stage 04 v2 OOF] Dispatching {len(folds)} folds in parallel on Modal L4 GPUs...")
    parts: list[pd.DataFrame] = []
    meta: dict[str, Any] = {"folds": {}}
    with app.run():
        for res in run_stage04_oof_fold.map(folds):
            df_p = pd.read_parquet(io.BytesIO(res["parquet_bytes"]))
            parts.append(df_p)
            meta["folds"][res["name"]] = {"rows": res["rows"], "metrics": res["metrics"], "elapsed_s": res["elapsed_s"]}
            print(f"  Received {res['name']}: {res['rows']:,} rows ({res['elapsed_s']}s)")

    # Fold 4: 2025-07-01..2026-11-13 directly from smooth-Platt Stage 04 v2 Hybrid NPZ
    hyb = np.load(HYBRID_NPZ_PATH, allow_pickle=True)
    te_dates = hyb["test_issue_date"].astype(str)
    m4 = te_dates >= "2025-07-01"
    df_f4 = pd.DataFrame(
        {
            "grid_id": hyb["test_grid_id"].astype(str)[m4],
            "issue_date": te_dates[m4],
            "oof_fold": "fold4_2025h2_2026",
            "weather_risk_24h": hyb["test_24h"][m4].astype(np.float32),
            "weather_risk_48h": hyb["test_48h"][m4].astype(np.float32),
            "weather_risk_72h": hyb["test_72h"][m4].astype(np.float32),
        }
    )
    parts.append(df_f4)
    meta["folds"]["fold4_2025h2_2026"] = {"rows": int(len(df_f4)), "source": HYBRID_NPZ_PATH.name}

    oof = pd.concat(parts, ignore_index=True).sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert oof.isna().sum().sum() == 0, "Nulls found in Stage 04 v2 OOF!"
    for h in ("24h", "48h", "72h"):
        c = f"weather_risk_{h}"
        assert float(oof[c].min()) >= 0.0 and float(oof[c].max()) <= 1.0, f"Invalid probs in {c}"
    oof.to_parquet(OOF_OUT_PATH, index=False)
    meta["total_rows"] = int(len(oof))
    meta["date_range"] = [str(oof["issue_date"].min()), str(oof["issue_date"].max())]
    meta["elapsed_total_s"] = round(time.time() - t0, 1)
    OOF_META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 04 v2 OOF] Saved {len(oof):,} rows ({meta['date_range']}) -> {OOF_OUT_PATH} ({meta['elapsed_total_s']}s)")


if __name__ == "__main__":
    main()
