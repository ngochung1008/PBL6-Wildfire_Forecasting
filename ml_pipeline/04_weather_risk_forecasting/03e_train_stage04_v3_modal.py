"""Step 2 (Stage 04 v3 — Modal L4 GPU): Multi-Architecture Suite targeting High-Precision Tail,
Fresh Ignitions (`fire_self_3d == 0`), and Underrepresented Ecoregions (`dong_nam_bo`, etc.).

Runs 2 parallel GPU pipelines against `/vol/weather_forecast_grid_features_v3.parquet`:
  1. `train_stage04_v3_stgnn()`: True 2D Spatio-Temporal Graph Neural Network (`WildfireSTGNN`)
     over the full `(L=14, N=460)` Vietnam graph (1-hop Queen-8 + 2-hop ring + Ecoregion pooling
     + dilated causal temporal conv, joint `[24h, 48h, 72h]` head, regime/region-balanced BCE).
  2. `train_stage04_v3_gbdt_specialists(horizon)` fanned out across `["24h", "48h", "72h"]`:
     - Global GBDT v3 (`LightGBM` + `XGBoost CUDA` + `CatBoost GPU`)
     - Fresh-Ignition Specialist (`LGBM-Fresh` + `CatBoost-Fresh`, trained on `fire_self_3d == 0`
       with 1.35x weight on `dong_nam_bo`/`bac_trung_bo`/`dong_bac`)
     - Ecoregion-Conditioned Residual Booster (`LGBM-EcoRes`, `init_score=logit(global_gbdt)`,
       2.0x focus weight on `dong_nam_bo`/`bac_trung_bo`/`dong_bac`)

Run (outside sandbox for Modal auth):
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03e_train_stage04_v3_modal.py
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
LOCAL_OUT_DIR = PROJECT_ROOT / "models" / "weather_risk_v3"

VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v3.parquet"

HORIZON_TARGET = {
    "24h": "target_fire_24h",
    "48h": "target_fire_48h",
    "72h": "target_fire_72h",
}
NON_FEATURE_COLS = {
    "grid_id", "issue_date", "year", "ecoregion",
    "target_fire_24h", "target_fire_48h", "target_fire_72h",
}
FOCUS_ECOREGIONS = {"dong_nam_bo", "bac_trung_bo", "dong_bac"}

try:
    import modal

    app = modal.App("wildfire-stage04-v3")
    vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=False)
except ImportError:
    modal, app, vol = None, None, None


if app is not None:
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1")
        .pip_install(
            "numpy", "pandas", "pyarrow", "scikit-learn", "scipy",
            "joblib", "lightgbm", "xgboost", "catboost", "torch",
        )
    )

    @app.function(image=_IMAGE, gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
    def train_stage04_v3_stgnn() -> dict[str, Any]:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from sklearn.metrics import average_precision_score, roc_auc_score
        from torch.utils.data import DataLoader, Dataset

        t0 = time.time()
        print("[STGNN-v3] Loading v3 panel ...", flush=True)
        df = pd.read_parquet(VOL_DATA_PATH)
        df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
        df["grid_id"] = df["grid_id"].astype(str)
        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

        unique_dates = sorted(df["issue_date"].unique().tolist())
        unique_grids = sorted(df["grid_id"].unique().tolist())
        n_t, n_g = len(unique_dates), len(unique_grids)
        assert n_g == 460 and len(df) == n_t * n_g

        eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
        eco_map = {e: i for i, e in enumerate(eco_cats)}
        eco_ids = df.iloc[:n_g]["ecoregion"].astype(str).map(eco_map).to_numpy(dtype=np.int64)
        eco_names_g = df.iloc[:n_g]["ecoregion"].astype(str).tolist()

        # Build normalized graph adjacency matrices: 1-hop Queen-8 (A1), 2-hop ring (A2), Ecoregion pool (E)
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
                    cheb = max(abs(dl), abs(do))
                    if cheb == 1:
                        A1[i, j] = 1.0
                    elif cheb == 2:
                        A2[i, j] = 1.0
        A1 = A1 / np.maximum(A1.sum(axis=1, keepdims=True), 1.0)
        A2 = A2 / np.maximum(A2.sum(axis=1, keepdims=True), 1.0)
        eco_arr = np.asarray(eco_names_g)
        E_pool = (eco_arr[:, None] == eco_arr[None, :]).astype(np.float32)
        np.fill_diagonal(E_pool, 0.0)
        E_pool = E_pool / np.maximum(E_pool.sum(axis=1, keepdims=True), 1.0)

        num_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
        X_raw = df[num_cols].to_numpy(dtype=np.float32).reshape(n_t, n_g, len(num_cols))
        Y_all = np.stack([df[HORIZON_TARGET[h]].to_numpy(dtype=np.float32).reshape(n_t, n_g) for h in ("24h", "48h", "72h")], axis=-1)
        cloud_2d = df["cloud_obscured"].to_numpy(dtype=np.float32).reshape(n_t, n_g)
        fresh_2d = (df["fire_self_3d"].to_numpy(dtype=np.float32).reshape(n_t, n_g) == 0.0).astype(np.float32)
        years = df["year"].to_numpy(dtype=np.int16).reshape(n_t, n_g)[:, 0]
        focus_eco_g = np.array([1.0 if e in FOCUS_ECOREGIONS else 0.0 for e in eco_names_g], dtype=np.float32)

        tr_t = (years >= 2012) & (years <= 2022)
        mu = X_raw[tr_t].reshape(-1, len(num_cols)).mean(axis=0)
        sd = np.maximum(X_raw[tr_t].reshape(-1, len(num_cols)).std(axis=0), 1e-4)
        X_std = np.clip((X_raw - mu) / sd, -8.0, 8.0).astype(np.float32)

        seq_len = 14
        t_tr = np.flatnonzero(tr_t & (np.arange(n_t) >= seq_len - 1))
        t_va = np.flatnonzero((years >= 2023) & (years <= 2024))
        t_te = np.flatnonzero(years >= 2025)

        class DayWindowDS(Dataset):
            def __init__(self, t_indices: np.ndarray) -> None:
                self.t_indices = t_indices

            def __len__(self) -> int:
                return len(self.t_indices)

            def __getitem__(self, idx: int):
                ti = int(self.t_indices[idx])
                return X_std[ti - seq_len + 1 : ti + 1], Y_all[ti], cloud_2d[ti], fresh_2d[ti]

        class SpatialMixBlock(nn.Module):
            def __init__(self, h_dim: int, dropout: float = 0.30) -> None:
                super().__init__()
                self.proj = nn.Linear(h_dim * 4, h_dim)
                self.norm = nn.LayerNorm(h_dim)
                self.drop = nn.Dropout(dropout)

            def forward(self, h: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, ep: torch.Tensor) -> torch.Tensor:
                # h: (B, L, N, H)
                h_a1 = torch.einsum("ij,bljh->blih", a1, h)
                h_a2 = torch.einsum("ij,bljh->blih", a2, h)
                h_ep = torch.einsum("ij,bljh->blih", ep, h)
                out = self.drop(F.gelu(self.norm(self.proj(torch.cat([h, h_a1, h_a2, h_ep], dim=-1)))))
                return h + out

        class TemporalDilatedBlock(nn.Module):
            def __init__(self, h_dim: int, dilation: int, dropout: float = 0.30) -> None:
                super().__init__()
                self.pad = 2 * dilation
                self.conv = nn.Conv1d(h_dim, h_dim, kernel_size=3, dilation=dilation)
                self.bn = nn.BatchNorm1d(h_dim)
                self.drop = nn.Dropout(dropout)

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                # h: (B, L, N, H)
                b, l, n, d = h.shape
                x = h.permute(0, 2, 3, 1).reshape(b * n, d, l)
                y = self.drop(F.gelu(self.bn(self.conv(F.pad(x, (self.pad, 0))))))
                y = y.reshape(b, n, d, l).permute(0, 3, 1, 2)
                return h + y

        class WildfireSTGNN(nn.Module):
            def __init__(self, in_f: int, n_eco: int, h_dim: int = 96, dropout: float = 0.30) -> None:
                super().__init__()
                self.eco_emb = nn.Embedding(n_eco, 8)
                self.in_proj = nn.Sequential(
                    nn.Linear(in_f, h_dim), nn.LayerNorm(h_dim), nn.GELU(), nn.Dropout(dropout * 0.5)
                )
                self.sp1 = SpatialMixBlock(h_dim, dropout)
                self.tm1a = TemporalDilatedBlock(h_dim, dilation=1, dropout=dropout)
                self.tm1b = TemporalDilatedBlock(h_dim, dilation=2, dropout=dropout)
                self.sp2 = SpatialMixBlock(h_dim, dropout)
                self.tm2 = TemporalDilatedBlock(h_dim, dilation=4, dropout=dropout)
                self.head = nn.Sequential(
                    nn.Linear(h_dim * 2 + 8, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(h_dim, 3),
                )

            def forward(self, x: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, ep: torch.Tensor, eco_id: torch.Tensor) -> torch.Tensor:
                h = self.in_proj(x)
                h = self.tm1b(self.tm1a(self.sp1(h, a1, a2, ep)))
                h_last = self.tm2(self.sp2(h, a1, a2, ep))[:, -1]
                h_mean = h[:, -3:].mean(dim=1)
                eb = self.eco_emb(eco_id).unsqueeze(0).expand(h_last.size(0), -1, -1)
                return self.head(torch.cat([h_last, h_mean, eb], dim=-1))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        a1_t = torch.from_numpy(A1).to(device)
        a2_t = torch.from_numpy(A2).to(device)
        ep_t = torch.from_numpy(E_pool).to(device)
        eco_t = torch.from_numpy(eco_ids).to(device)
        focus_t = torch.from_numpy(focus_eco_g).to(device).view(1, n_g, 1)

        torch.manual_seed(42)
        np.random.seed(42)
        model = WildfireSTGNN(len(num_cols), len(eco_cats), h_dim=96, dropout=0.30).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
        epochs = 22
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        tr_dl = DataLoader(DayWindowDS(t_tr), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
        va_dl = DataLoader(DayWindowDS(t_va), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)
        te_dl = DataLoader(DayWindowDS(t_te), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)

        @torch.no_grad()
        def eval_dl(dl: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            model.eval()
            ps, ys, fs = [], [], []
            for xb, yb, _, fb in dl:
                xb = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(xb, a1_t, a2_t, ep_t, eco_t)
                ps.append(torch.sigmoid(logits).float().cpu().numpy().reshape(-1, 3))
                ys.append(yb.numpy().reshape(-1, 3))
                fs.append(fb.numpy().reshape(-1))
            return np.concatenate(ps, axis=0), np.concatenate(ys, axis=0), np.concatenate(fs, axis=0)

        best_score = -1.0
        best_state = None
        best_ep = 0
        stale = 0
        history = []
        for ep in range(1, epochs + 1):
            te0 = time.time()
            model.train()
            tr_loss = 0.0
            n_step = 0
            for xb, yb, cb, fb in tr_dl:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                cb = cb.to(device, non_blocking=True).unsqueeze(-1)
                fb = fb.to(device, non_blocking=True).unsqueeze(-1)

                w = torch.ones_like(yb)
                w = torch.where((yb == 0.0) & (cb == 1.0), torch.full_like(w, 0.75), w)
                w = torch.where((yb == 1.0) & (fb == 1.0), w * 1.20, w)
                w = w * (1.0 + 0.30 * focus_t)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(xb, a1_t, a2_t, ep_t, eco_t)
                    loss_mat = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    loss = (loss_mat * w).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_loss += float(loss.item())
                n_step += 1
            sched.step()

            pv, yv, fv = eval_dl(va_dl)
            fm = fv == 1.0
            ap_all = [float(average_precision_score(yv[:, j], pv[:, j])) for j in range(3)]
            ap_fr = [float(average_precision_score(yv[fm, j], pv[fm, j])) for j in range(3)]
            score = 0.65 * float(np.mean(ap_all)) + 0.35 * float(np.mean(ap_fr))
            history.append({"ep": ep, "loss": round(tr_loss / max(n_step, 1), 5), "val_ap": [round(x, 5) for x in ap_all], "val_fr_ap": [round(x, 5) for x in ap_fr], "score": round(score, 5), "s": round(time.time() - te0, 1)})
            print(f"  [STGNN ep={ep:02d}] loss={tr_loss/max(n_step,1):.5f} val_ap={[round(x,4) for x in ap_all]} fr_ap={[round(x,4) for x in ap_fr]} score={score:.5f} ({time.time()-te0:.1f}s)", flush=True)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ep = ep
                stale = 0
            else:
                stale += 1
                if stale >= 6:
                    print(f"  [STGNN] early stop at ep={ep}, best_ep={best_ep}", flush=True)
                    break

        model.load_state_dict(best_state)
        pv, yv, _ = eval_dl(va_dl)
        pt, yt, _ = eval_dl(te_dl)
        for j, h in enumerate(("24h", "48h", "72h")):
            print(f"  [STGNN BEST {h}] Test PR={average_precision_score(yt[:, j], pt[:, j]):.5f} ROC={roc_auc_score(yt[:, j], pt[:, j]):.5f}", flush=True)

        npz_buf = io.BytesIO()
        np.savez_compressed(
            npz_buf,
            val_24h=pv[:, 0].astype(np.float32), val_48h=pv[:, 1].astype(np.float32), val_72h=pv[:, 2].astype(np.float32),
            test_24h=pt[:, 0].astype(np.float32), test_48h=pt[:, 1].astype(np.float32), test_72h=pt[:, 2].astype(np.float32),
            y_val_24h=yv[:, 0].astype(np.int8), y_val_48h=yv[:, 1].astype(np.int8), y_val_72h=yv[:, 2].astype(np.int8),
            y_test_24h=yt[:, 0].astype(np.int8), y_test_48h=yt[:, 1].astype(np.int8), y_test_72h=yt[:, 2].astype(np.int8),
        )
        ckpt_buf = io.BytesIO()
        torch.save(
            {
                "model_state": best_state, "in_features": len(num_cols), "feature_cols": num_cols,
                "eco_map": eco_map, "scaler_mu": mu, "scaler_sd": sd, "seq_len": seq_len,
                "best_epoch": best_ep, "best_val_score": best_score, "history": history,
            },
            ckpt_buf,
        )
        return {
            "npz_bytes": npz_buf.getvalue(),
            "ckpt_bytes": ckpt_buf.getvalue(),
            "history": history,
            "best_epoch": best_ep,
            "elapsed_s": round(time.time() - t0, 1),
        }

    @app.function(image=_IMAGE, gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
    def train_stage04_v3_gbdt_horizon(horizon: str) -> dict[str, Any]:
        import lightgbm as lgb
        import xgboost as xgb
        from catboost import CatBoostClassifier
        from scipy.special import logit
        from sklearn.metrics import average_precision_score

        t0 = time.time()
        tcol = HORIZON_TARGET[horizon]
        print(f"[GBDT-v3 {horizon}] Loading v3 panel ...", flush=True)
        df = pd.read_parquet(VOL_DATA_PATH)
        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

        eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
        eco_map = {e: i for i, e in enumerate(eco_cats)}
        df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)
        feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

        tr_m = (df["year"] >= 2012) & (df["year"] <= 2022)
        va_m = (df["year"] >= 2023) & (df["year"] <= 2024)
        te_m = df["year"] >= 2025

        X_tr = df.loc[tr_m, feature_cols].copy()
        X_va = df.loc[va_m, feature_cols].copy()
        X_te = df.loc[te_m, feature_cols].copy()
        for fr in (X_tr, X_va, X_te):
            for c in fr.columns:
                fr[c] = fr[c].astype(np.int32 if c == "ecoregion_id" else np.float32)

        y_tr = df.loc[tr_m, tcol].to_numpy(dtype=np.int32)
        y_va = df.loc[va_m, tcol].to_numpy(dtype=np.int32)
        y_te = df.loc[te_m, tcol].to_numpy(dtype=np.int32)

        cloud_tr = df.loc[tr_m, "cloud_obscured"].to_numpy(dtype=np.int8)
        eco_tr = df.loc[tr_m, "ecoregion"].astype(str).to_numpy()
        is_focus_tr = np.isin(eco_tr, list(FOCUS_ECOREGIONS))

        fr_tr = df.loc[tr_m, "fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
        fr_va = X_va["fire_self_3d"].to_numpy() == 0.0
        fr_te = X_te["fire_self_3d"].to_numpy() == 0.0

        sw_gl = np.where((y_tr == 0) & (cloud_tr == 1), 0.75, 1.0).astype(np.float32)
        sw_fr = (sw_gl * np.where(is_focus_tr, 1.35, 1.0)).astype(np.float32)
        sw_eco = (sw_gl * np.where(is_focus_tr, 2.00, 0.75)).astype(np.float32)

        # 1. Global GBDT v3 (LGB + XGB CUDA + CatBoost GPU)
        lgb_g = lgb.LGBMClassifier(
            n_estimators=1800, learning_rate=0.025, num_leaves=63, min_child_samples=120,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.60,
            reg_alpha=2.0, reg_lambda=6.0, random_state=42, n_jobs=8, verbose=-1,
        )
        lgb_g.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(70, verbose=False)])

        xgb_g = xgb.XGBClassifier(
            n_estimators=1800, learning_rate=0.025, max_depth=7, min_child_weight=25,
            subsample=0.80, colsample_bytree=0.60, reg_alpha=2.0, reg_lambda=6.0,
            tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=70, random_state=42,
        )
        xgb_g.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=[(X_va, y_va)], verbose=False)

        cat_g = CatBoostClassifier(
            iterations=1800, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
            eval_metric="Logloss", task_type="GPU", random_seed=42, verbose=False,
        )
        cat_g.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=(X_va, y_va), early_stopping_rounds=70, verbose=False)

        pva_l = lgb_g.predict_proba(X_va)[:, 1].astype(np.float32)
        pva_x = xgb_g.predict_proba(X_va)[:, 1].astype(np.float32)
        pva_c = cat_g.predict_proba(X_va)[:, 1].astype(np.float32)
        pte_l = lgb_g.predict_proba(X_te)[:, 1].astype(np.float32)
        pte_x = xgb_g.predict_proba(X_te)[:, 1].astype(np.float32)
        pte_c = cat_g.predict_proba(X_te)[:, 1].astype(np.float32)

        # 2. Fresh-Ignition Specialist Ensemble (LGB-Fresh + CatBoost-Fresh)
        lgb_f = lgb.LGBMClassifier(
            n_estimators=1400, learning_rate=0.025, num_leaves=47, min_child_samples=150,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.60,
            reg_alpha=2.5, reg_lambda=8.0, random_state=43, n_jobs=8, verbose=-1,
        )
        lgb_f.fit(X_tr.loc[fr_tr], y_tr[fr_tr], sample_weight=sw_fr[fr_tr], eval_set=[(X_va.loc[fr_va], y_va[fr_va])], callbacks=[lgb.early_stopping(60, verbose=False)])

        cat_f = CatBoostClassifier(
            iterations=1400, learning_rate=0.035, depth=6, l2_leaf_reg=10.0,
            eval_metric="Logloss", task_type="GPU", random_seed=43, verbose=False,
        )
        cat_f.fit(X_tr.loc[fr_tr], y_tr[fr_tr], sample_weight=sw_fr[fr_tr], eval_set=(X_va.loc[fr_va], y_va[fr_va]), early_stopping_rounds=60, verbose=False)

        pva_fl = lgb_f.predict_proba(X_va)[:, 1].astype(np.float32)
        pva_fc = cat_f.predict_proba(X_va)[:, 1].astype(np.float32)
        pte_fl = lgb_f.predict_proba(X_te)[:, 1].astype(np.float32)
        pte_fc = cat_f.predict_proba(X_te)[:, 1].astype(np.float32)

        # 3. Ecoregion-Conditioned Residual Booster (init_score = mean global logit)
        def _sl(p: np.ndarray) -> np.ndarray:
            return logit(np.clip(p.astype(np.float64), 1e-5, 1.0 - 1e-5))

        ptr_g = (lgb_g.predict_proba(X_tr)[:, 1] + xgb_g.predict_proba(X_tr)[:, 1] + cat_g.predict_proba(X_tr)[:, 1]) / 3.0
        pva_g = (pva_l + pva_x + pva_c) / 3.0
        z_tr_g = _sl(ptr_g)
        z_va_g = _sl(pva_g)

        dtr = lgb.Dataset(X_tr, label=y_tr, weight=sw_eco, init_score=z_tr_g)
        dva = lgb.Dataset(X_va, label=y_va, init_score=z_va_g, reference=dtr)
        lgb_eco_res = lgb.train(
            {
                "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02,
                "num_leaves": 15, "max_depth": 4, "min_child_samples": 200,
                "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
                "lambda_l1": 5.0, "lambda_l2": 15.0, "seed": 44, "num_threads": 8, "verbose": -1,
            },
            dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        dz_va_eco = lgb_eco_res.predict(X_va, raw_score=True).astype(np.float32)
        dz_te_eco = lgb_eco_res.predict(X_te, raw_score=True).astype(np.float32)

        def _ni(a):
            a = np.asarray(a, dtype=np.float64)
            return a / (a.sum() + 1e-12)

        imp_b = (_ni(lgb_g.feature_importances_) + _ni(xgb_g.feature_importances_) + _ni(cat_g.get_feature_importance())) / 3.0
        top_feats = [
            {"feature": c, "importance": round(float(v), 5)}
            for c, v in sorted(zip(feature_cols, imp_b), key=lambda x: x[1], reverse=True)[:25]
        ]

        print(
            f"  [GBDT-v3 {horizon}] Test PR: LGB={average_precision_score(y_te, pte_l):.5f} "
            f"XGB={average_precision_score(y_te, pte_x):.5f} CAT={average_precision_score(y_te, pte_c):.5f} "
            f"| Fresh(LGB/CAT) on fresh={average_precision_score(y_te[fr_te], pte_fl[fr_te]):.5f}/{average_precision_score(y_te[fr_te], pte_fc[fr_te]):.5f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

        npz_buf = io.BytesIO()
        np.savez_compressed(
            npz_buf,
            y_val=y_va.astype(np.int8), y_test=y_te.astype(np.int8),
            val_lgb=pva_l, val_xgb=pva_x, val_cat=pva_c,
            val_fr_lgb=pva_fl, val_fr_cat=pva_fc, val_dz_eco=dz_va_eco,
            test_lgb=pte_l, test_xgb=pte_x, test_cat=pte_c,
            test_fr_lgb=pte_fl, test_fr_cat=pte_fc, test_dz_eco=dz_te_eco,
        )
        jb_buf = io.BytesIO()
        joblib.dump(
            {
                "horizon": horizon, "feature_cols": feature_cols, "ecoregion_map": eco_map,
                "lgbm_model": lgb_g, "xgb_model": xgb_g, "cat_model": cat_g,
                "fresh_lgb_model": lgb_f, "fresh_cat_model": cat_f,
                "eco_res_model": lgb_eco_res, "top_features": top_feats,
            },
            jb_buf, compress=3,
        )
        return {"horizon": horizon, "npz_bytes": npz_buf.getvalue(), "joblib_bytes": jb_buf.getvalue(), "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stage 04 v3 Modal] Launching STGNN + 3x GBDT/Specialist horizons in parallel on L4 GPUs...")
    with app.run():
        stgnn_call = train_stage04_v3_stgnn.spawn()
        gbdt_results = list(train_stage04_v3_gbdt_horizon.map(["24h", "48h", "72h"]))
        stgnn_res = stgnn_call.get()

    (LOCAL_OUT_DIR / "stgnn_v3_preds.npz").write_bytes(stgnn_res["npz_bytes"])
    (LOCAL_OUT_DIR / "stage04_v3_stgnn.pt").write_bytes(stgnn_res["ckpt_bytes"])
    (LOCAL_OUT_DIR / "stgnn_v3_history.json").write_text(json.dumps(stgnn_res["history"], indent=2), encoding="utf-8")
    print(f"  Saved STGNN v3 (best_ep={stgnn_res['best_epoch']}, {stgnn_res['elapsed_s']}s)")

    for r in gbdt_results:
        h = r["horizon"]
        (LOCAL_OUT_DIR / f"gbdt_v3_preds_{h}.npz").write_bytes(r["npz_bytes"])
        (LOCAL_OUT_DIR / f"gbdt_v3_{h}.joblib").write_bytes(r["joblib_bytes"])
        print(f"  Saved GBDT v3 {h} ({r['elapsed_s']}s)")
    print(f"[Stage 04 v3 Modal] ALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
