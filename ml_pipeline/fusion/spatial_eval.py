"""Bộ đo kiểm chuẩn Rigid và Spatial r=1 (~30km) cho cảnh báo cháy rừng toàn Việt Nam."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from ml_pipeline.core.config.settings import GRID_GEOJSON_PATH


def build_spatial_neighbor_map(
    grid_geojson_path: Path = GRID_GEOJSON_PATH,
    grid_step_deg: float = 0.25,
) -> dict[str, list[str]]:
    """Tạo ánh xạ lân cận Chebyshev `r=1` (~28-35km) quanh mỗi ô lưới 0.25°."""
    p = Path(grid_geojson_path)
    centers: list[tuple[str, float, float]] = []
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p, columns=["grid_id"])
        for gid in df["grid_id"].astype(str).unique():
            parts = gid.split("_")
            lat_c = int(parts[2]) / 100.0 + 0.125
            lon_c = int(parts[3]) / 100.0 + 0.125
            centers.append((gid, lat_c, lon_c))
    else:
        raw = json.loads(p.read_text(encoding="utf-8"))
        for feat in raw["features"]:
            gid = str(feat["properties"]["grid_id"])
            coords = feat["geometry"]["coordinates"][0]
            lons = [pt[0] for pt in coords]
            lats = [pt[1] for pt in coords]
            centers.append((gid, 0.5 * (min(lats) + max(lats)), 0.5 * (min(lons) + max(lons))))

    tol = grid_step_deg + 1e-3
    neighbors: dict[str, list[str]] = {}
    for gid_a, lat_a, lon_a in centers:
        neighbors[gid_a] = [
            gid_b
            for gid_b, lat_b, lon_b in centers
            if abs(lat_a - lat_b) <= tol and abs(lon_a - lon_b) <= tol
        ]
    return neighbors


def _safe_binary_aucs(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.0
    return (
        float(average_precision_score(y_true, y_score)),
        float(roc_auc_score(y_true, y_score)),
    )


def evaluate_rigid_and_spatial(
    df: pd.DataFrame,
    score_col: str,
    label_col: str = "label_clean",
    date_col: str = "issue_date",
    threshold: float = 0.5,
    neighbor_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Đánh giá hiệu năng theo 2 chuẩn: Rigid (khớp đúng ô) và Spatial `r=1 (~30km)`."""
    valid = df[df[label_col].notna()].copy()
    if valid.empty:
        return {"rigid": {}, "spatial_r1_30km": {}}

    y_true = valid[label_col].astype(int).to_numpy()
    y_score = pd.to_numeric(valid[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    y_pred = (y_score >= threshold).astype(int)

    # 1. Rigid cell-level metrics
    pr_r, roc_r = _safe_binary_aucs(y_true, y_score)
    p_r, rec_r, f1_r, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tp_r = int(((y_pred == 1) & (y_true == 1)).sum())
    fp_r = int(((y_pred == 1) & (y_true == 0)).sum())
    fn_r = int(((y_pred == 0) & (y_true == 1)).sum())
    tn_r = int(((y_pred == 0) & (y_true == 0)).sum())

    # 2. Spatial r=1 (~30km) matching theo từng ngày
    nmap = neighbor_map if neighbor_map is not None else build_spatial_neighbor_map()
    valid["_y"] = y_true
    valid["_s"] = y_score
    valid["_p"] = y_pred

    # Ánh xạ nhanh cặp (date, grid_id) có dương tính thật và dự báo dương tính
    pos_keys = set(zip(valid.loc[valid["_y"] == 1, date_col], valid.loc[valid["_y"] == 1, "grid_id"]))
    pred_keys = set(zip(valid.loc[valid["_p"] == 1, date_col], valid.loc[valid["_p"] == 1, "grid_id"]))

    dates = valid[date_col].tolist()
    gids = valid["grid_id"].tolist()

    spatial_target = np.zeros(len(valid), dtype=int)
    pred_sp_hit = np.zeros(len(valid), dtype=int)
    true_sp_hit = np.zeros(len(valid), dtype=int)

    for idx, (d, gid, yt, yp) in enumerate(zip(dates, gids, y_true.tolist(), y_pred.tolist())):
        nbrs = nmap.get(gid, [gid])
        has_true_nbr = any((d, n) in pos_keys for n in nbrs)
        spatial_target[idx] = 1 if has_true_nbr else 0
        if yp == 1 and has_true_nbr:
            pred_sp_hit[idx] = 1
        if yt == 1 and any((d, n) in pred_keys for n in nbrs):
            true_sp_hit[idx] = 1

    sp_tp_pred = int(pred_sp_hit.sum())
    sp_fp = int((y_pred == 1).sum()) - sp_tp_pred
    sp_tp_true = int(true_sp_hit.sum())
    sp_fn = int((y_true == 1).sum()) - sp_tp_true

    sp_prec = sp_tp_pred / max(1, sp_tp_pred + sp_fp)
    sp_rec = sp_tp_true / max(1, sp_tp_true + sp_fn)
    sp_f1 = (2.0 * sp_prec * sp_rec / (sp_prec + sp_rec)) if (sp_prec + sp_rec) > 0 else 0.0
    pr_sp, roc_sp = _safe_binary_aucs(spatial_target, y_score)

    return {
        "threshold": round(float(threshold), 4),
        "n_samples": int(len(valid)),
        "rigid": {
            "pr_auc": round(pr_r, 4),
            "roc_auc": round(roc_r, 4),
            "precision": round(float(p_r), 4),
            "recall": round(float(rec_r), 4),
            "f1_score": round(float(f1_r), 4),
            "tp": tp_r,
            "fp": fp_r,
            "fn": fn_r,
            "tn": tn_r,
        },
        "spatial_r1_30km": {
            "pr_auc": round(pr_sp, 4),
            "roc_auc": round(roc_sp, 4),
            "precision": round(float(sp_prec), 4),
            "recall": round(float(sp_rec), 4),
            "f1_score": round(float(sp_f1), 4),
            "spatial_tp_alerts": sp_tp_pred,
            "spatial_fp": sp_fp,
            "spatial_tp_events": sp_tp_true,
            "spatial_fn": sp_fn,
        },
    }
