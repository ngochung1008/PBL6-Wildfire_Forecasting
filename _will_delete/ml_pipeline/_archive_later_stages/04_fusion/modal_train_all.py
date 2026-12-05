"""Orchestrator chạy huấn luyện Giai đoạn 3 trên Modal Cloud GPU (T4) & đồng bộ artifacts."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import modal

app = modal.App("wildfire-multimodal-phase3")

GPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "numpy>=1.26.0", "pandas>=2.2.0", "pyarrow>=15.0.0", "scipy>=1.12.0", "scikit-learn>=1.4.0",
        "geopandas>=0.14.0", "shapely>=2.0.0", "pyproj>=3.6.0", "rasterio>=1.3.9",
        "torch>=2.2.0", "torchvision>=0.17.0", "timm>=0.9.16", "ultralytics>=8.2.0",
        "segmentation-models-pytorch>=0.3.3", "opencv-python-headless>=4.9.0", "Pillow>=10.2.0",
        "lightgbm>=4.3.0", "catboost>=1.2.3", "xgboost>=2.0.3", "requests>=2.31.0", "PyYAML>=6.0",
    )
    .workdir("/app")
    .env({"PYTHONPATH": "/app", "YOLO_VERBOSE": "False"})
    .add_local_dir("src", remote_path="/app/src")
    .add_local_file("data/processed/vietnam_grid_025_forest.geojson", "/app/data/processed/vietnam_grid_025_forest.geojson")
    .add_local_file("data/processed/cross_verified_labels.parquet", "/app/data/processed/cross_verified_labels.parquet")
    .add_local_file("data/interim/static_cells.parquet", "/app/data/interim/static_cells.parquet")
    .add_local_file("data/interim/modis_fire_pixels.parquet", "/app/data/interim/modis_fire_pixels.parquet")
)


def _pack(paths: dict[str, Path]) -> dict[str, bytes]:
    return {k: p.read_bytes() for k, p in paths.items() if p.is_file()}


def _save(bundle: dict[str, bytes], mapping: dict[str, Path]) -> None:
    for key, dst in mapping.items():
        if key in bundle:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(bundle[key])


@app.function(image=GPU_IMAGE, gpu="T4", timeout=1500, memory=16384)
def remote_train_model1(points_per_region: int = 18, epochs: int = 18) -> dict[str, bytes]:
    """Tải Sentinel-2 + ESA WorldCover 5 vùng VN và huấn luyện U-Net (ResNet34) trên T4."""
    from ml_pipeline.models.forest_seg.crawl_sentinel2_worldcover import run_crawl
    from ml_pipeline.models.forest_seg.train_forest_seg import train_forest_unet, update_forest_mask_grid_from_model

    work_dir, out_dir = Path("/tmp/forest_seg"), Path("/tmp/out_model1")
    manifest = run_crawl(
        provider="earth_search_stac", points_per_region=points_per_region, max_cloud=20.0,
        download_worldcover_tiles=True, metadata_only=False, out_dir=work_dir,
    )
    metrics = train_forest_unet(manifest, out_dir=out_dir, epochs=epochs, batch_size=8, device_str="cuda")
    mask_path = work_dir / "forest_mask_grid.parquet"
    update_forest_mask_grid_from_model(Path(metrics["checkpoint_path"]), manifest, out_mask_path=mask_path, device_str="cuda")
    print("[Modal Model 1]", json.dumps(metrics))
    return _pack({
        "ckpt": out_dir / "forest_unet_resnet34.pt",
        "metrics": out_dir / "metrics.json",
        "mask": mask_path,
        "manifest": work_dir / "sentinel2_worldcover_manifest.parquet",
    })


@app.function(image=GPU_IMAGE, gpu="T4", timeout=1800, memory=16384)
def remote_train_model2(max_train: int = 3200, epochs_yolo: int = 12, epochs_cls: int = 6) -> dict[str, bytes]:
    """Tải FASDD + FIgLib, train YOLOv8 & ConvNeXt trên T4 và suy luận Himawari-9 RGB."""
    import pandas as pd
    from ml_pipeline.ingestion.himawari_hsd import fetch_vietnam_optical_rgb_patch
    from ml_pipeline.models.smoke_det.smoke_detector import SmokeDetectionInference
    from ml_pipeline.models.smoke_det.train_smoke_det import download_and_extract_fasdd_balanced, train_figlib_convnext, train_yolov8_smoke

    out_dir = Path("/tmp/out_model2")
    data_yaml = download_and_extract_fasdd_balanced(Path("/tmp/fasdd"), {"train": max_train, "valid": 700, "test": 700})
    yolo_m = train_yolov8_smoke(data_yaml, out_dir=out_dir, model_name="yolov8n.pt", epochs=epochs_yolo, batch=32, device=0)
    print("[Modal Model 2 YOLO]", json.dumps(yolo_m))
    cls_m = train_figlib_convnext(out_dir=out_dir, figlib_dir=Path("/tmp/figlib"), max_sequences=24, frames_per_seq=6, epochs=epochs_cls, device_str="cuda")

    infer = SmokeDetectionInference.from_artifacts(
        yolo_weights=out_dir / "yolo_smoke_best.pt",
        convnext_ckpt=Path(cls_m["convnext_weights"]) if "convnext_weights" in cls_m else None,
        device="cuda",
    )
    smoke_frames: list[pd.DataFrame] = []
    for s_iso in ["2024-03-15T06:00:00Z", "2024-04-02T06:00:00Z", "2025-03-10T06:00:00Z", "2025-03-15T06:00:00Z", "2025-03-25T06:00:00Z", "2025-04-05T06:00:00Z"]:
        try:
            dt = datetime.fromisoformat(s_iso.replace("Z", "+00:00"))
            png_p = Path(f"/tmp/h09_rgb_{dt:%Y%m%d_%H%M}.png")
            patch = fetch_vietnam_optical_rgb_patch(dt, save_png_path=png_p)
            smoke_frames.append(infer.score_himawari_rgb_frame(png_p, patch["grid_lats"], patch["grid_lons"], dt))
        except Exception as exc:
            print(f"[Model 2 H09 skip {s_iso}] {exc}")

    smoke_parquet = Path("/tmp/smoke_10m.parquet")
    if smoke_frames:
        pd.concat(smoke_frames, ignore_index=True).to_parquet(smoke_parquet, index=False)

    combined = {"model": "Model 2 (YOLOv8n FASDD + ConvNeXt FIgLib)", **yolo_m, **cls_m, "himawari_slots_scored": len(smoke_frames)}
    (out_dir / "metrics.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print("[Modal Model 2]", json.dumps(combined))
    return _pack({"yolo": out_dir / "yolo_smoke_best.pt", "convnext": out_dir / "figlib_convnext.pt", "metrics": out_dir / "metrics.json", "smoke_10m": smoke_parquet})


@app.function(image=GPU_IMAGE, gpu="T4", timeout=1200, memory=16384)
def remote_train_models_3_4_and_fusion(forest_mask_bytes: bytes, smoke_10m_bytes: bytes | None = None) -> dict[str, bytes]:
    """Chạy Model 3 (IsoForest+AE), Model 4 (LightGBM+CatBoost+Platt) & Meta-Fusion Test 2025."""
    import numpy as np
    import pandas as pd
    from ml_pipeline.core.config.settings import CROSS_VERIFIED_LABELS_PATH, DATA_INTERIM_DIR, FOREST_SEG_DATA_DIR, MODEL_ARTIFACT_DIRS, REPORTS_DIR, SYNCED_DATA_DIR
    from ml_pipeline.ingestion.himawari_hsd import fetch_vietnam_thermal_ir_patch
    from ml_pipeline.sync.temporal_aligner import assign_causal_issue_date, load_grid_metadata, snap_to_10m_slot_utc, utc_to_ict
    from ml_pipeline.fusion.evaluate_multimodal import run_multimodal_evaluation
    from ml_pipeline.models.thermal_anom.train_thermal_anom import build_causal_thermal_frame, train_thermal_anomaly_models
    from ml_pipeline.models.weather_risk.train_weather_risk import train_weather_risk_ensemble

    for d in [FOREST_SEG_DATA_DIR, SYNCED_DATA_DIR, REPORTS_DIR, *MODEL_ARTIFACT_DIRS.values()]:
        d.mkdir(parents=True, exist_ok=True)
    (FOREST_SEG_DATA_DIR / "forest_mask_grid.parquet").write_bytes(forest_mask_bytes)
    if smoke_10m_bytes:
        (SYNCED_DATA_DIR / "smoke_10m.parquet").write_bytes(smoke_10m_bytes)

    grid_meta = load_grid_metadata()
    ir_rows = []
    for s_iso in ["2024-03-15T06:00:00Z", "2024-04-02T06:00:00Z", "2025-03-10T06:00:00Z", "2025-03-15T06:00:00Z", "2025-03-25T06:00:00Z", "2025-04-05T06:00:00Z"]:
        try:
            dt = datetime.fromisoformat(s_iso.replace("Z", "+00:00"))
            ir = fetch_vietnam_thermal_ir_patch(dt)
            lats, lons, dbt = ir["grid_lats"], ir["grid_lons"], ir["delta_bt_k"]
            ts_utc = snap_to_10m_slot_utc(dt)[0]
            issue_d = str(assign_causal_issue_date(pd.DatetimeIndex([ts_utc])).iloc[0])
            vals = [(r.grid_id, r.ecoregion, float(np.nanmax(dbt[np.abs(lats - r.lat_center) <= 0.125][:, np.abs(lons - r.lon_center) <= 0.125]))) for r in grid_meta.itertuples(index=False)]
            tmp = pd.DataFrame(vals, columns=["grid_id", "ecoregion", "delta_bt_k"])
            tmp["contextual_delta_bt_k"] = tmp["delta_bt_k"] - tmp.groupby("ecoregion")["delta_bt_k"].transform("median")
            tmp["issue_date"], tmp["slot_10m_utc"], tmp["timestamp_10m_ict"] = issue_d, ts_utc, utc_to_ict(pd.DatetimeIndex([ts_utc]))[0]
            ir_rows.append(tmp)
        except Exception as exc:
            print(f"[Model 3 IR skip {s_iso}] {exc}")

    live_ir = pd.concat(ir_rows, ignore_index=True) if ir_rows else None
    cv_df = pd.read_parquet(CROSS_VERIFIED_LABELS_PATH, columns=["grid_id", "issue_date", "label_clean", "ecoregion", "fire_prev_30d", "days_since_fire", "vpd_mean", "t2m_max_7d"])
    t_frame = build_causal_thermal_frame(cv_df, pd.read_parquet(DATA_INTERIM_DIR / "modis_fire_pixels.parquet"), live_ir)
    train_thermal_anomaly_models(t_frame, epochs=16, device_str="cuda")
    train_weather_risk_ensemble()
    rep = run_multimodal_evaluation(reports_dir=REPORTS_DIR)
    print("[Modal Fusion Comparison]", json.dumps(rep["comparison_test_2025"], indent=2))
    return _pack({
        "m3_ae": MODEL_ARTIFACT_DIRS["thermal_anom"] / "autoencoder.pt",
        "m3_iso": MODEL_ARTIFACT_DIRS["thermal_anom"] / "scaler_isoforest.pkl",
        "m3_metrics": MODEL_ARTIFACT_DIRS["thermal_anom"] / "metrics.json",
        "m3_val": MODEL_ARTIFACT_DIRS["thermal_anom"] / "thermal_scores_val2024.parquet",
        "m3_test": MODEL_ARTIFACT_DIRS["thermal_anom"] / "thermal_scores_test2025.parquet",
        "m4_lgb": MODEL_ARTIFACT_DIRS["weather_risk"] / "lgbm_model.pkl",
        "m4_cb": MODEL_ARTIFACT_DIRS["weather_risk"] / "catboost_model.cbm",
        "m4_platt": MODEL_ARTIFACT_DIRS["weather_risk"] / "platt_calibrator.pkl",
        "m4_metrics": MODEL_ARTIFACT_DIRS["weather_risk"] / "metrics.json",
        "m4_val": MODEL_ARTIFACT_DIRS["weather_risk"] / "weather_preds_val2024.parquet",
        "m4_test": MODEL_ARTIFACT_DIRS["weather_risk"] / "weather_preds_test2025.parquet",
        "fusion_pkl": MODEL_ARTIFACT_DIRS["fusion"] / "meta_fusion.pkl",
        "report_json": REPORTS_DIR / "multimodal_evaluation_report.json",
        "report_md": REPORTS_DIR / "multimodal_evaluation_summary.md",
    })


@app.local_entrypoint()
def main() -> None:
    """Chạy song song Model 1 + Model 2 trên Modal T4, sau đó chạy Model 3, 4 & Meta-Fusion."""
    from ml_pipeline.core.config.settings import FOREST_SEG_DATA_DIR, MODEL_ARTIFACT_DIRS, REPORTS_DIR, SYNCED_DATA_DIR

    h1, h2 = remote_train_model1.spawn(), remote_train_model2.spawn()
    res1, res2 = h1.get(), h2.get()
    _save(res1, {
        "ckpt": MODEL_ARTIFACT_DIRS["forest_seg"] / "forest_unet_resnet34.pt",
        "metrics": MODEL_ARTIFACT_DIRS["forest_seg"] / "metrics.json",
        "mask": FOREST_SEG_DATA_DIR / "forest_mask_grid.parquet",
        "manifest": FOREST_SEG_DATA_DIR / "sentinel2_worldcover_manifest.parquet",
    })
    _save(res2, {
        "yolo": MODEL_ARTIFACT_DIRS["smoke_det"] / "yolo_smoke_best.pt",
        "convnext": MODEL_ARTIFACT_DIRS["smoke_det"] / "figlib_convnext.pt",
        "metrics": MODEL_ARTIFACT_DIRS["smoke_det"] / "metrics.json",
        "smoke_10m": SYNCED_DATA_DIR / "smoke_10m.parquet",
    })
    res34 = remote_train_models_3_4_and_fusion.remote(res1["mask"], res2.get("smoke_10m"))
    _save(res34, {
        "m3_ae": MODEL_ARTIFACT_DIRS["thermal_anom"] / "autoencoder.pt",
        "m3_iso": MODEL_ARTIFACT_DIRS["thermal_anom"] / "scaler_isoforest.pkl",
        "m3_metrics": MODEL_ARTIFACT_DIRS["thermal_anom"] / "metrics.json",
        "m3_val": MODEL_ARTIFACT_DIRS["thermal_anom"] / "thermal_scores_val2024.parquet",
        "m3_test": MODEL_ARTIFACT_DIRS["thermal_anom"] / "thermal_scores_test2025.parquet",
        "m4_lgb": MODEL_ARTIFACT_DIRS["weather_risk"] / "lgbm_model.pkl",
        "m4_cb": MODEL_ARTIFACT_DIRS["weather_risk"] / "catboost_model.cbm",
        "m4_platt": MODEL_ARTIFACT_DIRS["weather_risk"] / "platt_calibrator.pkl",
        "m4_metrics": MODEL_ARTIFACT_DIRS["weather_risk"] / "metrics.json",
        "m4_val": MODEL_ARTIFACT_DIRS["weather_risk"] / "weather_preds_val2024.parquet",
        "m4_test": MODEL_ARTIFACT_DIRS["weather_risk"] / "weather_preds_test2025.parquet",
        "fusion_pkl": MODEL_ARTIFACT_DIRS["fusion"] / "meta_fusion.pkl",
        "report_json": REPORTS_DIR / "multimodal_evaluation_report.json",
        "report_md": REPORTS_DIR / "multimodal_evaluation_summary.md",
    })
    print("[Phase 3 Complete] Saved all Model 1-4 weights, synced parquets, and Test 2025 reports locally.")
