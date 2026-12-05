"""Huấn luyện Model 3 (Isolation Forest + Deep Autoencoder) chống rò rỉ tương lai."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ml_pipeline.core.config.settings import (
    CROSS_VERIFIED_LABELS_PATH,
    DATA_INTERIM_DIR,
    MODEL_ARTIFACT_DIRS,
    SYNCED_DATA_DIR,
)
from ml_pipeline.models.thermal_anom.thermal_detector import (
    THERMAL_FEATURE_COLS,
    HybridThermalAnomalyModel,
    ThermalAutoencoder,
)
from ml_pipeline.sync.build_cross_verified_labels import flag_confirmed_negative_pixels


def build_causal_thermal_frame(
    cv_df: pd.DataFrame,
    modis_pixels_df: pd.DataFrame,
    himawari_ir_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Xây dựng bảng đặc trưng nhiệt nhân quả STRICTLY `<= issue_date 16:00 ICT`."""
    df = cv_df.copy()
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")

    # 1. Điểm dị nhiệt sạch quan trắc TRONG NGÀY issue_date (không dùng target_date = d+1!)
    m = modis_pixels_df.copy()
    if "in_vietnam" in m.columns:
        m = m[m["in_vietnam"].fillna(True)].copy()
    m = flag_confirmed_negative_pixels(m)
    m = m[~m["is_negative_source"]].copy()
    m["issue_date"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d")

    today_agg = m.groupby(["grid_id", "issue_date"], as_index=False).agg(
        px_today=("frp_mw", "size"),
        frp_today_mw=("frp_mw", "max"),
    )
    df = df.merge(today_agg, on=["grid_id", "issue_date"], how="left")
    df["px_today"] = df["px_today"].fillna(0).astype(np.float32)
    df["frp_today_mw"] = df["frp_today_mw"].fillna(0.0).astype(np.float32)

    # 2. Rolling 3 ngày quá khứ trên từng ô lưới (chỉ nhìn lại <= issue_date)
    df = df.sort_values(["grid_id", "issue_date"]).reset_index(drop=True)
    df["frp_rolling_3d_max"] = (
        df.groupby("grid_id")["frp_today_mw"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).max())
        .astype(np.float32)
    )

    # 3. Nếu có dữ liệu Himawari-9 B07-B13 theo ngày -> ghép vào; fallback là excess nhiệt nền vùng theo tháng
    if himawari_ir_df is not None and not himawari_ir_df.empty:
        ir_daily = himawari_ir_df.groupby(["grid_id", "issue_date"], as_index=False)["contextual_delta_bt_k"].max()
        df = df.merge(ir_daily, on=["grid_id", "issue_date"], how="left")
    else:
        df["contextual_delta_bt_k"] = np.nan

    # Fallback vật lý nhân quả không rò rỉ (tính chuẩn theo Train <= 2023 sau hoặc dùng sai lệch nhiệt nền vùng)
    t2m = pd.to_numeric(df.get("t2m_max_7d", 30.0), errors="coerce").fillna(30.0)
    ecoreg = df.get("ecoregion", pd.Series("other", index=df.index)).fillna("other")
    train_mask = df["issue_date"] < "2024-01-01"
    reg_med_map = t2m[train_mask].groupby(ecoreg[train_mask]).median().to_dict()
    base_t2m = ecoreg.map(reg_med_map).fillna(30.0)
    proxy_dbt = np.clip((t2m - base_t2m) * 0.65 + np.log1p(df["frp_today_mw"]) * 1.1, -10.0, 25.0)
    df["contextual_delta_bt_k"] = df["contextual_delta_bt_k"].fillna(proxy_dbt).astype(np.float32)
    return df


def _eval_binary(y_true: np.ndarray, y_score: np.ndarray, thresh: float = 0.5) -> dict[str, float]:
    if len(np.unique(y_true)) < 2:
        return {"pr_auc": 0.0, "roc_auc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    pr = float(average_precision_score(y_true, y_score))
    roc = float(roc_auc_score(y_true, y_score))
    p, r, f1, _ = precision_recall_fscore_support(y_true, (y_score >= thresh).astype(int), average="binary", zero_division=0)
    return {"pr_auc": round(pr, 4), "roc_auc": round(roc, 4), "precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4)}


def train_thermal_anomaly_models(
    thermal_df: pd.DataFrame,
    out_dir: Path = MODEL_ARTIFACT_DIRS["thermal_anom"],
    epochs: int = 16,
    batch_size: int = 2048,
    device_str: str | None = None,
) -> tuple[HybridThermalAnomalyModel, dict[str, Any]]:
    """Huấn luyện Isolation Forest + Deep Autoencoder chỉ trên nền bình thường `<= 2023`."""
    train_df = thermal_df[(thermal_df["issue_date"] < "2024-01-01") & (thermal_df["label_clean"] == 0.0)].copy()
    val_df = thermal_df[(thermal_df["issue_date"] >= "2024-01-01") & (thermal_df["issue_date"] < "2025-01-01") & thermal_df["label_clean"].notna()].copy()
    test_df = thermal_df[(thermal_df["issue_date"] >= "2025-01-01") & thermal_df["label_clean"].notna()].copy()

    x_norm = HybridThermalAnomalyModel.extract_feature_matrix(train_df)
    scaler = StandardScaler().fit(x_norm)
    xs_norm = scaler.transform(x_norm).astype(np.float32)

    # Fit Isolation Forest trên tập con lấy mẫu chuẩn từ bình thường <= 2023
    rng = np.random.default_rng(42)
    iso_idx = rng.choice(len(xs_norm), size=min(120_000, len(xs_norm)), replace=False)
    iso = IsolationForest(n_estimators=200, contamination=0.03, max_samples=512, random_state=42, n_jobs=-1)
    iso.fit(xs_norm[iso_idx])

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    ae = ThermalAutoencoder(in_dim=len(THERMAL_FEATURE_COLS)).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.MSELoss()
    ae_loader = DataLoader(TensorDataset(torch.from_numpy(xs_norm[iso_idx])), batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        ae.train()
        for (xb,) in ae_loader:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(ae(xb), xb)
            loss.backward()
            opt.step()

    # Hiệu chuẩn quy mô thống kê CHỈ trên train bình thường (chống rò rỉ Val/Test)
    tmp_model = HybridThermalAnomalyModel(scaler, iso, ae, {"iso_med": 0.0, "iso_scale": 1.0, "ae_med": 0.0, "ae_scale": 1.0}, str(device))
    iso_raw_tr, ae_raw_tr = tmp_model.raw_anomaly_components(train_df.iloc[iso_idx])
    ae_log_tr = np.log1p(np.clip(ae_raw_tr, 0.0, None))
    cal = {
        "iso_med": float(np.median(iso_raw_tr)),
        "iso_scale": float(max(1e-4, np.std(iso_raw_tr))),
        "ae_med": float(np.median(ae_log_tr)),
        "ae_scale": float(max(1e-4, np.std(ae_log_tr))),
    }
    model = HybridThermalAnomalyModel(scaler, iso, ae, cal, str(device))
    model.save(out_dir)

    val_scores = model.score_dataframe(val_df)
    test_scores = model.score_dataframe(test_df)

    # Đánh giá trên 2 góc độ minh bạch: (1) phát hiện cụm dị nhiệt tức thời trong ngày, (2) tín hiệu nhân quả sang ngày t+1
    val_df_out = val_df[["grid_id", "issue_date"]].assign(thermal_anomaly_score=val_scores)
    test_df_out = test_df[["grid_id", "issue_date"]].assign(thermal_anomaly_score=test_scores)
    val_df_out.to_parquet(out_dir / "thermal_scores_val2024.parquet", index=False)
    test_df_out.to_parquet(out_dir / "thermal_scores_test2025.parquet", index=False)

    y_active_test = (test_df["px_today"].to_numpy() >= 1).astype(int)
    metrics = {
        "model": "Model 3 (Isolation Forest + Deep Autoencoder)",
        "train_normal_rows": int(len(train_df)),
        "val_2024_nextday_metrics": _eval_binary(val_df["label_clean"].astype(int).to_numpy(), val_scores),
        "test_2025_active_thermal_detection": _eval_binary(y_active_test, test_scores),
        "test_2025_nextday_causal_signal": _eval_binary(test_df["label_clean"].astype(int).to_numpy(), test_scores),
    }

    live_10m_path = SYNCED_DATA_DIR / "thermal_10m.parquet"
    if live_10m_path.is_file():
        live_df = pd.read_parquet(live_10m_path)
        live_df["thermal_anomaly_score"] = model.score_dataframe(live_df)
        live_df.to_parquet(live_10m_path, index=False)
        metrics["live_thermal_10m_rows_scored"] = int(len(live_df))

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 3 Isolation Forest + Deep Autoencoder")
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()

    cv_cols = [
        "grid_id", "issue_date", "label_clean", "ecoregion",
        "fire_prev_30d", "days_since_fire", "vpd_mean", "t2m_max_7d",
    ]
    cv_df = pd.read_parquet(CROSS_VERIFIED_LABELS_PATH, columns=cv_cols)
    modis_df = pd.read_parquet(DATA_INTERIM_DIR / "modis_fire_pixels.parquet")
    live_ir = pd.read_parquet(SYNCED_DATA_DIR / "thermal_10m.parquet") if (SYNCED_DATA_DIR / "thermal_10m.parquet").is_file() else None

    frame = build_causal_thermal_frame(cv_df, modis_df, live_ir)
    _, metrics = train_thermal_anomaly_models(frame, epochs=args.epochs)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
