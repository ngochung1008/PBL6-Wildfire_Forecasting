"""Step 4a (Stage 04 v4 — Modal L4 GPU): Multi-Architecture Suite with Human-Activity Features
(`Lunar Calendar` + `OSM Vietnam` + `ESA WorldCover 10m Edge`).

Runs 4 parallel Modal L4 GPUs against `/vol/weather_forecast_grid_features_v4.parquet`:
  - 1x `WildfireSTGNN v4` (2D Graph + Dilated Temporal Conv)
  - 3x `GBDT v4 + Fresh Specialist + Eco-Residual` (`24h`, `48h`, `72h`)

Run (outside sandbox for Modal auth):
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03g_train_stage04_v4_modal.py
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
LOCAL_OUT_DIR = PROJECT_ROOT / "models" / "weather_risk_v4"

VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v4.parquet"
HORIZON_TARGET = {"24h": "target_fire_24h", "48h": "target_fire_48h", "72h": "target_fire_72h"}
NON_FEATURE_COLS = {"grid_id", "issue_date", "year", "ecoregion", "target_fire_24h", "target_fire_48h", "target_fire_72h"}
FOCUS_ECOREGIONS = {"dong_nam_bo", "bac_trung_bo", "dong_bac"}

try:
    import modal

    app = modal.App("wildfire-stage04-v4")
    vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=False)
except ImportError:
    modal, app, vol = None, None, None


if app is not None:
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1")
        .pip_install("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "joblib", "lightgbm", "xgboost", "catboost", "torch")
    )

    @app.function(image=_IMAGE, gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
    def train_stage04_v4_stgnn() -> dict[str, Any]:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from sklearn.metrics import average_precision_score, roc_auc_score
        from torch.utils.data import DataLoader, Dataset

        t0 = time.time()
        df = pd.read_parquet(VOL_DATA_PATH)
        df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
        df["grid_id"] = df["grid_id"].astype(str)
        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

        unique_dates = sorted(df["issue_date"].unique().tolist())
        unique_grids = sorted(df["grid_id"].unique().tolist())
        n_t, n_g = len(unique_dates), len(unique_grids)
        eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
        eco_map = {e: i for i, e in enumerate(eco_cats)}
        eco_ids = df.iloc[:n_g]["ecoregion"].astype(str).map(eco_map).to_numpy(dtype=np.int64)
        eco_names_g = df.iloc[:n_g]["ecoregion"].astype(str).tolist()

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
        ea = np.asarray(eco_names_g)
        Ep = (ea[:, None] == ea[None, :]).astype(np.float32)
        np.fill_diagonal(Ep, 0.0)
        Ep /= np.maximum(Ep.sum(axis=1, keepdims=True), 1.0)

        num_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
        X_raw = df[num_cols].to_numpy(dtype=np.float32).reshape(n_t, n_g, len(num_cols))
        Y_all = np.stack([df[HORIZON_TARGET[h]].to_numpy(dtype=np.float32).reshape(n_t, n_g) for h in ("24h", "48h", "72h")], axis=-1)
        cl_2d = df["cloud_obscured"].to_numpy(dtype=np.float32).reshape(n_t, n_g)
        fr_2d = (df["fire_self_3d"].to_numpy(dtype=np.float32).reshape(n_t, n_g) == 0.0).astype(np.float32)
        years = df["year"].to_numpy(dtype=np.int16).reshape(n_t, n_g)[:, 0]
        foc_g = np.array([1.0 if e in FOCUS_ECOREGIONS else 0.0 for e in eco_names_g], dtype=np.float32)

        tr_t = (years >= 2012) & (years <= 2022)
        mu = X_raw[tr_t].reshape(-1, len(num_cols)).mean(axis=0)
        sd = np.maximum(X_raw[tr_t].reshape(-1, len(num_cols)).std(axis=0), 1e-4)
        X_std = np.clip((X_raw - mu) / sd, -8.0, 8.0).astype(np.float32)

        seq_len = 14
        t_tr = np.flatnonzero(tr_t & (np.arange(n_t) >= seq_len - 1))
        t_va = np.flatnonzero((years >= 2023) & (years <= 2024))
        t_te = np.flatnonzero(years >= 2025)

        class DayDS(Dataset):
            def __init__(self, idx):
                self.idx = idx
            def __len__(self):
                return len(self.idx)
            def __getitem__(self, i):
                ti = int(self.idx[i])
                return X_std[ti - seq_len + 1 : ti + 1], Y_all[ti], cl_2d[ti], fr_2d[ti]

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
        ei_t, ft = torch.from_numpy(eco_ids).to(dev), torch.from_numpy(foc_g).to(dev).view(1, n_g, 1)

        torch.manual_seed(42)
        np.random.seed(42)
        model = STGNN(len(num_cols), len(eco_cats)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
        epochs = 22
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        tr_dl = DataLoader(DayDS(t_tr), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
        va_dl = DataLoader(DayDS(t_va), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)
        te_dl = DataLoader(DayDS(t_te), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)

        @torch.no_grad()
        def ev(dl):
            model.eval()
            ps, ys, fs = [], [], []
            for xb, yb, _, fb in dl:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    ps.append(torch.sigmoid(model(xb.to(dev), a1_t, a2_t, ep_t, ei_t)).float().cpu().numpy().reshape(-1, 3))
                ys.append(yb.numpy().reshape(-1, 3))
                fs.append(fb.numpy().reshape(-1))
            return np.concatenate(ps), np.concatenate(ys), np.concatenate(fs)

        best_sc, best_st, best_ep, stale, hist = -1.0, None, 0, 0, []
        for ep in range(1, epochs + 1):
            te0 = time.time()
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
            pv, yv, fv = ev(va_dl)
            fm = fv == 1.0
            ap_a = [float(average_precision_score(yv[:, j], pv[:, j])) for j in range(3)]
            ap_f = [float(average_precision_score(yv[fm, j], pv[fm, j])) for j in range(3)]
            sc = 0.65 * float(np.mean(ap_a)) + 0.35 * float(np.mean(ap_f))
            hist.append({"ep": ep, "val_ap": [round(x, 5) for x in ap_a], "val_fr_ap": [round(x, 5) for x in ap_f], "score": round(sc, 5)})
            print(f"  [STGNN-v4 ep={ep:02d}] ap={[round(x,4) for x in ap_a]} fr={[round(x,4) for x in ap_f]} sc={sc:.5f} ({time.time()-te0:.1f}s)", flush=True)
            if sc > best_sc:
                best_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ep = ep
                stale = 0
            else:
                stale += 1
                if stale >= 6:
                    break
        model.load_state_dict(best_st)
        pv, yv, _ = ev(va_dl)
        pt, yt, _ = ev(te_dl)
        for j, h in enumerate(("24h", "48h", "72h")):
            print(f"  [STGNN-v4 BEST {h}] Test PR={average_precision_score(yt[:, j], pt[:, j]):.5f} ROC={roc_auc_score(yt[:, j], pt[:, j]):.5f}", flush=True)

        npz_b = io.BytesIO()
        np.savez_compressed(
            npz_b,
            val_24h=pv[:, 0].astype(np.float32), val_48h=pv[:, 1].astype(np.float32), val_72h=pv[:, 2].astype(np.float32),
            test_24h=pt[:, 0].astype(np.float32), test_48h=pt[:, 1].astype(np.float32), test_72h=pt[:, 2].astype(np.float32),
            y_val_24h=yv[:, 0].astype(np.int8), y_val_48h=yv[:, 1].astype(np.int8), y_val_72h=yv[:, 2].astype(np.int8),
            y_test_24h=yt[:, 0].astype(np.int8), y_test_48h=yt[:, 1].astype(np.int8), y_test_72h=yt[:, 2].astype(np.int8),
        )
        ck_b = io.BytesIO()
        torch.save({"model_state": best_st, "in_features": len(num_cols), "feature_cols": num_cols, "eco_map": eco_map, "best_epoch": best_ep, "history": hist}, ck_b)
        return {"npz_bytes": npz_b.getvalue(), "ckpt_bytes": ck_b.getvalue(), "history": hist, "best_epoch": best_ep, "elapsed_s": round(time.time() - t0, 1)}

    @app.function(image=_IMAGE, gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
    def train_stage04_v4_gbdt_horizon(horizon: str) -> dict[str, Any]:
        import lightgbm as lgb
        import xgboost as xgb
        from catboost import CatBoostClassifier
        from sklearn.metrics import average_precision_score

        t0 = time.time()
        tcol = HORIZON_TARGET[horizon]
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
        cl_tr = df.loc[tr_m, "cloud_obscured"].to_numpy(dtype=np.int8)
        is_foc = np.isin(df.loc[tr_m, "ecoregion"].astype(str).to_numpy(), list(FOCUS_ECOREGIONS))
        fr_tr = df.loc[tr_m, "fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
        fr_va = X_va["fire_self_3d"].to_numpy() == 0.0
        fr_te = X_te["fire_self_3d"].to_numpy() == 0.0

        sw_gl = np.where((y_tr == 0) & (cl_tr == 1), 0.75, 1.0).astype(np.float32)
        sw_fr = (sw_gl * np.where(is_foc, 1.35, 1.0)).astype(np.float32)

        lm = lgb.LGBMClassifier(n_estimators=1800, learning_rate=0.025, num_leaves=63, min_child_samples=120, subsample=0.80, subsample_freq=1, colsample_bytree=0.55, reg_alpha=2.0, reg_lambda=6.0, random_state=42, n_jobs=8, verbose=-1)
        lm.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(70, verbose=False)])
        xm = xgb.XGBClassifier(n_estimators=1800, learning_rate=0.025, max_depth=7, min_child_weight=25, subsample=0.80, colsample_bytree=0.55, reg_alpha=2.0, reg_lambda=6.0, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=70, random_state=42)
        xm.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=[(X_va, y_va)], verbose=False)
        cm = CatBoostClassifier(iterations=1800, learning_rate=0.035, depth=6, l2_leaf_reg=8.0, eval_metric="Logloss", task_type="GPU", random_seed=42, verbose=False)
        cm.fit(X_tr, y_tr, sample_weight=sw_gl, eval_set=(X_va, y_va), early_stopping_rounds=70, verbose=False)

        lf = lgb.LGBMClassifier(n_estimators=1400, learning_rate=0.025, num_leaves=47, min_child_samples=150, subsample=0.80, subsample_freq=1, colsample_bytree=0.55, reg_alpha=2.5, reg_lambda=8.0, random_state=43, n_jobs=8, verbose=-1)
        lf.fit(X_tr.loc[fr_tr], y_tr[fr_tr], sample_weight=sw_fr[fr_tr], eval_set=[(X_va.loc[fr_va], y_va[fr_va])], callbacks=[lgb.early_stopping(60, verbose=False)])
        cf = CatBoostClassifier(iterations=1400, learning_rate=0.035, depth=6, l2_leaf_reg=10.0, eval_metric="Logloss", task_type="GPU", random_seed=43, verbose=False)
        cf.fit(X_tr.loc[fr_tr], y_tr[fr_tr], sample_weight=sw_fr[fr_tr], eval_set=(X_va.loc[fr_va], y_va[fr_va]), early_stopping_rounds=60, verbose=False)

        pva_l, pte_l = lm.predict_proba(X_va)[:, 1].astype(np.float32), lm.predict_proba(X_te)[:, 1].astype(np.float32)
        pva_x, pte_x = xm.predict_proba(X_va)[:, 1].astype(np.float32), xm.predict_proba(X_te)[:, 1].astype(np.float32)
        pva_c, pte_c = cm.predict_proba(X_va)[:, 1].astype(np.float32), cm.predict_proba(X_te)[:, 1].astype(np.float32)
        pva_fl, pte_fl = lf.predict_proba(X_va)[:, 1].astype(np.float32), lf.predict_proba(X_te)[:, 1].astype(np.float32)
        pva_fc, pte_fc = cf.predict_proba(X_va)[:, 1].astype(np.float32), cf.predict_proba(X_te)[:, 1].astype(np.float32)

        def _ni(a):
            a = np.asarray(a, dtype=np.float64)
            return a / (a.sum() + 1e-12)
        imp_b = (_ni(lm.feature_importances_) + _ni(xm.feature_importances_) + _ni(cm.get_feature_importance())) / 3.0
        top_f = [{"feature": c, "importance": round(float(v), 5)} for c, v in sorted(zip(feature_cols, imp_b), key=lambda x: x[1], reverse=True)[:30]]

        print(f"  [GBDT-v4 {horizon}] Test PR: LGB={average_precision_score(y_te, pte_l):.5f} XGB={average_precision_score(y_te, pte_x):.5f} CAT={average_precision_score(y_te, pte_c):.5f} | Fresh={average_precision_score(y_te[fr_te], pte_fc[fr_te]):.5f} ({time.time()-t0:.1f}s)", flush=True)
        npz_b = io.BytesIO()
        np.savez_compressed(
            npz_b, y_val=y_va.astype(np.int8), y_test=y_te.astype(np.int8),
            val_lgb=pva_l, val_xgb=pva_x, val_cat=pva_c, val_fr_lgb=pva_fl, val_fr_cat=pva_fc,
            test_lgb=pte_l, test_xgb=pte_x, test_cat=pte_c, test_fr_lgb=pte_fl, test_fr_cat=pte_fc,
        )
        jb_b = io.BytesIO()
        joblib.dump({"horizon": horizon, "feature_cols": feature_cols, "top_features": top_f}, jb_b, compress=3)
        return {"horizon": horizon, "npz_bytes": npz_b.getvalue(), "top_features": top_f, "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with app.run():
        sc = train_stage04_v4_stgnn.spawn()
        gr = list(train_stage04_v4_gbdt_horizon.map(["24h", "48h", "72h"]))
        sr = sc.get()
    (LOCAL_OUT_DIR / "stgnn_v4_preds.npz").write_bytes(sr["npz_bytes"])
    (LOCAL_OUT_DIR / "stage04_v4_stgnn.pt").write_bytes(sr["ckpt_bytes"])
    (LOCAL_OUT_DIR / "stgnn_v4_history.json").write_text(json.dumps(sr["history"], indent=2), encoding="utf-8")
    for r in gr:
        h = r["horizon"]
        (LOCAL_OUT_DIR / f"gbdt_v4_preds_{h}.npz").write_bytes(r["npz_bytes"])
        (LOCAL_OUT_DIR / f"gbdt_v4_top_{h}.json").write_text(json.dumps(r["top_features"], indent=2), encoding="utf-8")
    print(f"[Stage 04 v4 Modal] ALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
