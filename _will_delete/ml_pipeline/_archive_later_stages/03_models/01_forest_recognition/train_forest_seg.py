"""Huấn luyện Model 1 (U-Net ResNet34) & cập nhật `forest_mask_grid.parquet` toàn Việt Nam."""

from __future__ import annotations

import argparse
import json
from datetime import timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ml_pipeline.core.config.settings import DATA_INTERIM_DIR, FOREST_SEG_DATA_DIR, MODEL_ARTIFACT_DIRS
from ml_pipeline.core.schemas.multimodal_schema import validate_multimodal_df
from ml_pipeline.models.forest_seg.crawl_sentinel2_worldcover import (
    bootstrap_worldcover_grid_summary,
    run_crawl,
)
from ml_pipeline.models.forest_seg.model_unet import (
    DEFAULT_PATCH_CHANNELS,
    ForestPatchDataset,
    ForestSegmentationInference,
    MaskedDiceBCELoss,
    build_forest_unet,
    compute_segmentation_metrics,
)


def split_patches_by_grid(manifest_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Chia train/val/test phân tầng theo `ecoregion` và nhóm theo `grid_id` chống rò rỉ không gian."""
    valid = manifest_df[manifest_df["patch_path"].astype(str).str.len() > 0].copy()
    valid = valid[valid["patch_path"].apply(lambda p: Path(p).is_file())].copy()
    if valid.empty:
        raise ValueError("Không tìm thấy patch Sentinel-2 hợp lệ nào trên đĩa để huấn luyện Model 1.")

    rng = np.random.default_rng(seed)
    grid_reg = valid[["grid_id", "ecoregion"]].drop_duplicates("grid_id").copy()
    grid_split: dict[str, str] = {}

    for _, grp in grid_reg.groupby("ecoregion"):
        gids = grp["grid_id"].tolist()
        rng.shuffle(gids)
        n = len(gids)
        n_train = max(1, int(round(0.70 * n)))
        n_val = max(1, int(round(0.15 * n))) if n >= 3 else 0
        for idx, gid in enumerate(gids):
            if idx < n_train:
                grid_split[gid] = "train"
            elif idx < n_train + n_val:
                grid_split[gid] = "val"
            else:
                grid_split[gid] = "test"

    valid["split"] = valid["grid_id"].map(grid_split).fillna("train")
    if (valid["split"] == "val").sum() == 0:
        valid.iloc[-1, valid.columns.get_loc("split")] = "val"
    if (valid["split"] == "test").sum() == 0:
        valid.iloc[-1, valid.columns.get_loc("split")] = "test"
    return valid


def _evaluate_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Đánh giá IoU / Dice gộp toàn bộ tập thay vì trung bình từng batch nhỏ."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            all_logits.append(model(x).cpu())
            all_masks.append(y.cpu())
    return compute_segmentation_metrics(torch.cat(all_logits, dim=0), torch.cat(all_masks, dim=0))


def train_forest_unet(
    manifest_df: pd.DataFrame,
    out_dir: Path = MODEL_ARTIFACT_DIRS["forest_seg"],
    epochs: int = 18,
    batch_size: int = 8,
    lr: float = 3e-4,
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    device_str: str | None = None,
) -> dict[str, Any]:
    """Huấn luyện U-Net (ResNet34) trên GPU T4 hoặc CPU và lưu trọng số tốt nhất theo Val IoU."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split_df = split_patches_by_grid(manifest_df)
    train_paths = split_df[split_df["split"] == "train"]["patch_path"].tolist()
    val_paths = split_df[split_df["split"] == "val"]["patch_path"].tolist()
    test_paths = split_df[split_df["split"] == "test"]["patch_path"].tolist()

    train_loader = DataLoader(ForestPatchDataset(train_paths, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ForestPatchDataset(val_paths, augment=False), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ForestPatchDataset(test_paths, augment=False), batch_size=batch_size, shuffle=False)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, arch_name = build_forest_unet(
        encoder_name=encoder_name, in_channels=DEFAULT_PATCH_CHANNELS, encoder_weights=encoder_weights
    )
    model = model.to(device)
    criterion = MaskedDiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_iou = -1.0
    best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(x)
        scheduler.step()

        val_m = _evaluate_loader(model, val_loader, device)
        if val_m["iou"] > best_val_iou:
            best_val_iou = val_m["iou"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            avg_loss = total_loss / max(1, len(train_paths))
            print(f"[Model 1 Epoch {epoch:02d}/{epochs}] loss={avg_loss:.4f} val_iou={val_m['iou']:.4f} val_dice={val_m['dice']:.4f}")

    model.load_state_dict(best_state)
    val_final = _evaluate_loader(model, val_loader, device)
    test_final = _evaluate_loader(model, test_loader, device)

    ckpt_path = out_dir / "forest_unet_resnet34.pt"
    torch.save(
        {
            "state_dict": best_state,
            "encoder_name": encoder_name,
            "arch_name": arch_name,
            "in_channels": DEFAULT_PATCH_CHANNELS,
            "threshold": 0.5,
        },
        ckpt_path,
    )

    metrics = {
        "model": "Model 1 (U-Net ResNet34 Sentinel-2 Forest Mask)",
        "arch_name": arch_name,
        "device": str(device),
        "n_train_patches": len(train_paths),
        "n_val_patches": len(val_paths),
        "n_test_patches": len(test_paths),
        "val_metrics": val_final,
        "test_metrics": test_final,
        "checkpoint_path": str(ckpt_path),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def update_forest_mask_grid_from_model(
    ckpt_path: Path,
    manifest_df: pd.DataFrame,
    static_cells_path: Path = DATA_INTERIM_DIR / "static_cells.parquet",
    out_mask_path: Path = FOREST_SEG_DATA_DIR / "forest_mask_grid.parquet",
    device_str: str | None = None,
) -> pd.DataFrame:
    """Cập nhật `forest_mask_grid.parquet` toàn quốc từ suy luận thực tế của Model 1."""
    device = device_str or ("cuda" if torch.cuda.is_available() else "cpu")
    infer = ForestSegmentationInference.from_checkpoint(ckpt_path, device=device)
    base_df = bootstrap_worldcover_grid_summary(static_cells_path)

    valid = manifest_df[manifest_df["patch_path"].astype(str).str.len() > 0].copy()
    valid = valid[valid["patch_path"].apply(lambda p: Path(p).is_file())].copy()
    if valid.empty:
        return base_df

    direct_records: list[dict[str, Any]] = []
    for row in valid.itertuples(index=False):
        with np.load(row.patch_path) as data:
            img = data["image"].astype(np.float32)
            scl = data["scl"] if "scl" in data else None
        pred_ratio = infer.predict_forest_ratio(img, scl=scl)
        direct_records.append(
            {
                "grid_id": row.grid_id,
                "ecoregion": row.ecoregion,
                "pred_ratio": pred_ratio,
                "ref_ratio": float(getattr(row, "tree_cover_ratio", pred_ratio)),
            }
        )

    pred_df = pd.DataFrame(direct_records)
    by_grid = pred_df.groupby("grid_id", as_index=False)["pred_ratio"].mean()
    # Hệ số hiệu chỉnh tỷ lệ giữa U-Net Sentinel-2 và ESA WorldCover cho từng vùng sinh thái
    reg_bias = (
        pred_df.assign(diff=pred_df["pred_ratio"] - pred_df["ref_ratio"])
        .groupby("ecoregion")["diff"]
        .median()
        .to_dict()
    )

    merged = base_df.merge(by_grid, on="grid_id", how="left")
    has_direct = merged["pred_ratio"].notna()
    bias_series = merged["ecoregion"].map(reg_bias).fillna(0.0).astype(np.float32)
    calibrated = np.clip(merged["forest_mask_ratio"] + bias_series, 0.0, 1.0)

    merged["forest_mask_ratio"] = np.where(has_direct, merged["pred_ratio"], calibrated).astype(np.float32)
    merged["is_forest_eligible"] = merged["forest_mask_ratio"] >= 0.20
    merged["model_version"] = np.where(has_direct, "unet_resnet34_s2_direct", "unet_resnet34_s2_calibrated")
    merged["updated_at_utc"] = pd.Timestamp.now(tz=timezone.utc)

    out_df = validate_multimodal_df(merged.drop(columns=["pred_ratio"]), "forest_mask_grid", strict=True)
    out_mask_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_mask_path, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 1 U-Net ResNet34 Sentinel-2 Forest Mask")
    parser.add_argument("--points-per-region", type=int, default=18)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-crawl", action="store_true")
    args = parser.parse_args()

    manifest_path = FOREST_SEG_DATA_DIR / "sentinel2_worldcover_manifest.parquet"
    if not args.skip_crawl or not manifest_path.is_file():
        manifest = run_crawl(
            provider="earth_search_stac",
            points_per_region=args.points_per_region,
            download_worldcover_tiles=True,
            metadata_only=False,
        )
    else:
        manifest = pd.read_parquet(manifest_path)

    metrics = train_forest_unet(manifest, epochs=args.epochs, batch_size=args.batch_size)
    update_forest_mask_grid_from_model(Path(metrics["checkpoint_path"]), manifest)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
