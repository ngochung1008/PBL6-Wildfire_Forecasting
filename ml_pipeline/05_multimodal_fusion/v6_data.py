"""Stage 05 v6 — Shared feature-frame builder & residual-stacker inference (Phase 0).

`build_feature_frame()` rebuilds EXACTLY the v5 / v5.6 feature lattice (same merges, same derived
columns, same order) by calling the original v4.5 / v5 functions, so predictions from saved bundles
reproduce the published metrics bit-for-bit.

`predict_stacker()` replays a bundle produced by `v55.fit_stacker` / `v5.fit_bagged_residual_stacker`:
    z = logit(weather_risk_h) + alpha * [lgb, lgb_fresh, xgb, cat, lr] @ coefs
    p = Platt(z) on forest-gated rows, 0 elsewhere.

CPU only.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_DIR = PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"
ANALYSIS_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "analysis"

MCD_PATH = EXT_DIR / "mcd64a1_burned_area_daily_460grid_2022h2_2026.parquet"
MCD_COLS = [
    "mcd64_has_coverage", "mcd64_burned_px_0d", "mcd64_burned_ha_0d",
    "mcd64_unc_mean_0d", "mcd64_unc_le3_px_0d", "mcd64_unmapped_frac",
    "mcd64_fire_24h_px1", "mcd64_fire_24h_px2",
    "mcd64_fire_48h_px1", "mcd64_fire_48h_px2",
    "mcd64_fire_72h_px1", "mcd64_fire_72h_px2",
    "mcd64_near_3d_px1", "mcd64_near_3d_px2",
]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MODS: dict[str, Any] = {}


def legacy_modules() -> dict[str, Any]:
    """Lazy-load the legacy v4.5 / v5_fresh / v5 training modules (they import heavy libs)."""
    if not _MODS:
        _MODS["v45"] = _load_mod("v45_mod", FUSION_DIR / "03e_train_multimodal_fusion_v45.py")
        _MODS["v5f"] = _load_mod("v5f_mod", FUSION_DIR / "03g_train_fresh_specialist_v5.py")
        _MODS["v5"] = _load_mod("v5_mod", FUSION_DIR / "03h_train_multimodal_fusion_v5.py")
    return _MODS


def m1_feature_cols() -> list[str]:
    m = legacy_modules()
    v45, v5, v5f = m["v45"], m["v5"], m["v5f"]
    return v45.BASE_B_COLS + v45.HUMAN_COLS + v45.NWP_BASE_COLS + v45.NWP_RICH_COLS + v5.NWP_T2T3_FWD_COLS + v5.ERA5_SM_COLS + v5f.PILLAR2_COLS


def lin_cols() -> list[str]:
    return list(legacy_modules()["v45"].LIN_COLS)


def _read_keyed(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["issue_date"] = d["issue_date"].astype(str)
    d["grid_id"] = d["grid_id"].astype(str)
    return d


def build_feature_frame(include_mcd: bool = True) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Return (df sorted by issue_date, grid_id; grids; 3x3 adjacency) — identical to v5.6 lines 79-113."""
    import joblib

    m = legacy_modules()
    v45, v5 = m["v45"], m["v5"]
    art_v45 = joblib.load(v5.V45_MODEL_PATH)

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
    nwp_b = _read_keyed(v45.NWP_BASE_PATH)
    nwp_r = _read_keyed(v45.NWP_RICH_PATH)
    nwp_h = _read_keyed(v45.NWP_HIST_PATH)
    era5_sm = _read_keyed(v5.ERA5_SM_PATH)
    tv_oof = _read_keyed(v5.TV_LITE_OOF_PATH)
    f13_oof = _read_keyed(v5.FRESH13_OOF_PATH)

    grids = sorted(base["grid_id"].unique().tolist())
    adj = v45.build_adj_3x3(grids)
    df = v45.prepare_dataset(base, nwp_b, nwp_r, nwp_h, art_v45["heat_map"], art_v45["eco_map"], adj, len(grids))
    df = v5.add_v5_features(df, era5_sm, tv_oof, f13_oof, adj, grids)

    if include_mcd:
        mcd = _read_keyed(MCD_PATH)
        df = df.merge(mcd[["issue_date", "grid_id"] + MCD_COLS], on=["issue_date", "grid_id"], how="left")
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert len(df) % len(grids) == 0, "Feature frame is not a dense day x grid lattice"
    return df, grids, adj


def predict_stacker(bundle: dict[str, Any], platt: Any, sub: pd.DataFrame, gate: np.ndarray, h: str) -> tuple[np.ndarray, np.ndarray]:
    """Replay a residual-stacker bundle. Returns (p_full with 0 outside gate, z_logit on gated rows)."""
    import xgboost as xgb
    from catboost import Pool

    v45 = legacy_modules()["v45"]
    g = sub.loc[gate]
    zb = v45.sl(g[f"weather_risk_{h}"].to_numpy())
    X = g[bundle["feature_cols"]].astype(np.float32)
    L = g[v45.LIN_COLS].astype(np.float32).to_numpy()

    n = len(bundle["lgbms"])
    d_l = sum(mm.predict(X, raw_score=True) for mm in bundle["lgbms"]) / n
    d_lf = sum(mm.predict(X, raw_score=True) for mm in bundle["lgbms_fresh"]) / n
    dx = xgb.DMatrix(X, base_margin=zb)
    d_x = sum(mm.predict(dx, output_margin=True) - zb for mm in bundle["xgbs"]) / n
    cp = Pool(X, baseline=zb)
    d_c = sum(mm.predict(cp, prediction_type="RawFormulaVal") - zb for mm in bundle["cats"]) / n
    d_r = v45.sl(bundle["lr"].predict_proba(bundle["scaler"].transform(L))[:, 1]) - zb

    D = np.column_stack([d_l, d_lf, d_x, d_c, d_r])
    z = zb + float(bundle["alpha"]) * (D @ np.asarray(bundle["coefs"], dtype=np.float64))
    p = np.zeros(len(sub), dtype=np.float32)
    p[gate] = np.clip(platt.predict_proba(z.reshape(-1, 1))[:, 1], 0.0, 1.0)
    return p, z
