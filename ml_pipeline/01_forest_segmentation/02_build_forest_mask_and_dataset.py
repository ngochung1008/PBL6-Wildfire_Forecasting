"""Bước 2 (Giai đoạn 01): Tiền xử lý, Chuẩn hóa Mặt nạ Rừng & Xây dựng PyTorch Dataset.

Nhiệm vụ chính:
1. Nâng cấp `data/01_forest_segmentation/processed/forest_mask_grid.parquet` (460 ô lưới 0.25°):
   - Tính trực tiếp từ `raw/worldcover_10m/*.tif` (10: Tree cover, 20: Shrubland, 30: Grassland, 95: Mangroves).
   - Trừ vùng mất rừng sau 2021 từ `raw/hansen_gfc_2000_2025/*lossyear*.tif` (`lossyear >= 22`, năm 2022–2024).
   - Bổ sung 2 cột mới: `shrub_20_ratio` và `grass_30_ratio` và kiểm chuẩn theo schema dự án.
2. Tái tạo 90 patch 10m cục bộ (`.npz` 6 kênh + mask) tại `data/01_forest_segmentation/processed/patches/`
   từ `raw/worldcover_10m/` + `raw/hansen_gfc_2000_2025/` để chạy offline 100% trên Windows, đồng thời
   cập nhật cột `patch_path` trong `sentinel2_worldcover_manifest.parquet`.
3. Cung cấp PyTorch `Dataset` & `DataLoader` sạch cho:
   - Pretrain RGB: `DeepGlobeForestDataset` (`raw/deepglobe_landcover/`)
   - Fine-tune 10m Việt Nam: `VietnamForestPatchDataset` (90 patch `.npz`, chia train/val/test theo `grid_id`).

Chạy trên Windows PowerShell:
    python ml_pipeline/01_forest_segmentation/02_build_forest_mask_and_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling as WarpResampling
from rasterio.warp import reproject, transform as rio_transform
from torch.utils.data import DataLoader, Dataset
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.core.config.settings import VIETNAM_FOREST_ECOREGIONS
from ml_pipeline.core.schemas.multimodal_schema import validate_multimodal_df

DATA_STAGE_DIR = PROJECT_ROOT / "data" / "01_forest_segmentation"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
WORLDCOVER_DIR = RAW_DIR / "worldcover_10m"
HANSEN_DIR = RAW_DIR / "hansen_gfc_2000_2025"
DEEPGLOBE_DIR = RAW_DIR / "deepglobe_landcover"
EUROSAT_DIR = RAW_DIR / "EuroSAT_RGB"
GRID_GEOJSON_PATH = PROJECT_ROOT / "data" / "processed" / "vietnam_grid_025_forest.geojson"

FOREST_VETO_THRESHOLD = 0.20
GRID_SAMPLE_PX = 300  # 300 x 300 = 90,000 pixels per 0.25-deg cell

# Phản xạ phổ tham chiếu Sentinel-2 [Red, Green, Blue, NIR, SWIR1, SWIR2] theo lớp WorldCover
_WC_SPECTRAL_PROFILES: dict[int, tuple[float, float, float, float, float, float]] = {
    10: (0.045, 0.065, 0.040, 0.360, 0.160, 0.080),  # Tree cover (rừng cây gỗ)
    20: (0.095, 0.110, 0.075, 0.270, 0.240, 0.155),  # Shrubland (cây bụi)
    30: (0.125, 0.135, 0.095, 0.255, 0.265, 0.175),  # Grassland (trảng cỏ)
    40: (0.115, 0.130, 0.090, 0.310, 0.220, 0.135),  # Cropland
    50: (0.210, 0.205, 0.195, 0.220, 0.280, 0.250),  # Built-up
    60: (0.240, 0.225, 0.190, 0.260, 0.340, 0.310),  # Bare land
    80: (0.030, 0.055, 0.075, 0.020, 0.015, 0.010),  # Water
    90: (0.060, 0.085, 0.065, 0.210, 0.120, 0.070),  # Herbaceous wetland
    95: (0.040, 0.060, 0.045, 0.290, 0.110, 0.055),  # Mangroves
}


def resolve_project_path(path_value: str | Path) -> Path:
    """Chuẩn hóa đường dẫn tương đối/tuyệt đối về đường dẫn hợp lệ trên hệ điều hành hiện tại."""
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _assign_ecoregion(lat_center: float, lon_center: float) -> str:
    for region_key, cfg in VIETNAM_FOREST_ECOREGIONS.items():
        lon_min, lat_min, lon_max, lat_max = cfg["bbox"]
        if lon_min <= lon_center <= lon_max and lat_min <= lat_center <= lat_max:
            return region_key
    return "other"


def _intersecting_datasets(
    datasets: list[rasterio.DatasetReader],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> list[rasterio.DatasetReader]:
    hits = []
    for ds in datasets:
        b = ds.bounds
        if not (b.right <= min_lon or b.left >= max_lon or b.top <= min_lat or b.bottom >= max_lat):
            hits.append(ds)
    return hits


def _read_bounds_mosaic(
    datasets: list[rasterio.DatasetReader],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    size_px: int = GRID_SAMPLE_PX,
) -> np.ndarray:
    """Đọc & ghép (mosaic) các GeoTIFF giao cắt đúng vùng `(min_lon, min_lat, max_lon, max_lat)`."""
    hits = _intersecting_datasets(datasets, min_lon, min_lat, max_lon, max_lat)
    if not hits:
        return np.zeros((size_px, size_px), dtype=np.uint8)
    res_x = (max_lon - min_lon) / size_px
    res_y = (max_lat - min_lat) / size_px
    arr, _ = rio_merge(
        hits,
        bounds=(min_lon, min_lat, max_lon, max_lat),
        res=(res_x, res_y),
        resampling=Resampling.nearest,
        nodata=0,
    )
    out = arr[0][:size_px, :size_px]
    if out.shape != (size_px, size_px):
        padded = np.zeros((size_px, size_px), dtype=out.dtype)
        padded[: out.shape[0], : out.shape[1]] = out
        return padded
    return out


def build_forest_mask_grid(
    out_path: Path = PROCESSED_DIR / "forest_mask_grid.parquet",
    sample_px: int = GRID_SAMPLE_PX,
    post_wc_loss_year_min: int = 22,  # >= 22 tương ứng mất rừng từ 2022–2024 (sau WorldCover 2021)
) -> pd.DataFrame:
    """Tổng hợp `forest_mask_grid.parquet` (460 ô lưới) từ `worldcover_10m` + trừ mất rừng Hansen `lossyear`."""
    gj = json.loads(GRID_GEOJSON_PATH.read_text(encoding="utf-8"))
    wc_paths = sorted(WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))
    loss_paths = sorted(HANSEN_DIR.glob("Hansen_GFC-*_lossyear_*.tif"))
    if not wc_paths:
        raise FileNotFoundError(f"Không tìm thấy GeoTIFF WorldCover tại {WORLDCOVER_DIR}")
    if not loss_paths:
        raise FileNotFoundError(f"Không tìm thấy GeoTIFF Hansen lossyear tại {HANSEN_DIR}")

    wc_readers = [rasterio.open(p) for p in wc_paths]
    loss_readers = [rasterio.open(p) for p in loss_paths]
    now_utc = pd.Timestamp.now(tz=timezone.utc)
    records: list[dict[str, Any]] = []

    try:
        for feat in gj["features"]:
            props = feat["properties"]
            gid = str(props["grid_id"])
            min_lon, min_lat = float(props["min_lon"]), float(props["min_lat"])
            max_lon, max_lat = float(props["max_lon"]), float(props["max_lat"])
            lat_c, lon_c = float(props["lat_center"]), float(props["lon_center"])

            wc_arr = _read_bounds_mosaic(wc_readers, min_lon, min_lat, max_lon, max_lat, size_px=sample_px)
            loss_arr = _read_bounds_mosaic(loss_readers, min_lon, min_lat, max_lon, max_lat, size_px=sample_px)

            n_px = int(wc_arr.size)
            tree_mask = wc_arr == 10
            recent_loss_mask = tree_mask & (loss_arr >= post_wc_loss_year_min)
            net_tree_mask = tree_mask & (~recent_loss_mask)

            tree_10 = float(tree_mask.sum() / n_px)
            shrub_20 = float((wc_arr == 20).sum() / n_px)
            grass_30 = float((wc_arr == 30).sum() / n_px)
            mangrove_95 = float((wc_arr == 95).sum() / n_px)
            loss_post21 = float(recent_loss_mask.sum() / n_px)
            forest_net = float(net_tree_mask.sum() / n_px)

            records.append(
                {
                    "grid_id": gid,
                    "ecoregion": _assign_ecoregion(lat_c, lon_c),
                    "forest_mask_ratio": np.float32(forest_net),
                    "tree_cover_10_ratio": np.float32(tree_10),
                    "shrub_20_ratio": np.float32(shrub_20),
                    "grass_30_ratio": np.float32(grass_30),
                    "mangrove_95_ratio": np.float32(mangrove_95),
                    "hansen_loss_post2021_ratio": np.float32(loss_post21),
                    "is_forest_eligible": bool(forest_net >= FOREST_VETO_THRESHOLD),
                    "pixel_count": int(n_px),
                    "model_version": "worldcover_10m_hansen2024_v2",
                    "updated_at_utc": now_utc,
                }
            )
    finally:
        for ds in wc_readers + loss_readers:
            ds.close()

    df = pd.DataFrame(records)
    df = validate_multimodal_df(df, "forest_mask_grid", strict=True)
    for col in ("shrub_20_ratio", "grass_30_ratio", "hansen_loss_post2021_ratio"):
        df[col] = df[col].astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def _reproject_patch_layer(
    readers: list[rasterio.DatasetReader],
    dst_transform: rasterio.Affine,
    dst_crs: str,
    patch_size: int,
    lat: float,
    lon: float,
) -> np.ndarray:
    """Chiếu lại lớp GeoTIFF (EPSG:4326) sang lưới UTM 10m `(patch_size, patch_size)`."""
    pad_deg = 0.03
    hits = _intersecting_datasets(readers, lon - pad_deg, lat - pad_deg, lon + pad_deg, lat + pad_deg)
    dst = np.zeros((patch_size, patch_size), dtype=np.uint8)
    for ds in hits:
        tmp = np.zeros((patch_size, patch_size), dtype=np.uint8)
        reproject(
            source=rasterio.band(ds, 1),
            destination=tmp,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=WarpResampling.nearest,
            src_nodata=0,
            dst_nodata=0,
        )
        fill = (dst == 0) & (tmp != 0)
        dst[fill] = tmp[fill]
    return dst


def _synthesize_offline_6ch_patch(
    wc_raw: np.ndarray,
    treecover2000: np.ndarray,
    lossyear: np.ndarray,
    gain: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Tạo tensor 6 kênh `[R, G, B, NIR, SWIR1, SWIR2]` nhất quán vật lý từ WorldCover + Hansen GFC."""
    rng = np.random.default_rng(seed)
    h, w = wc_raw.shape
    img = np.zeros((6, h, w), dtype=np.float32)

    # Khởi tạo nền phổ theo lớp phủ WorldCover
    for cls_id, profile in _WC_SPECTRAL_PROFILES.items():
        m = wc_raw == cls_id
        if m.any():
            for ch in range(6):
                img[ch, m] = profile[ch]

    # Điều chế cường độ tán rừng theo Hansen treecover2000 & biến động mất/tái sinh rừng
    tc_norm = np.clip(treecover2000.astype(np.float32) / 100.0, 0.0, 1.0)
    img[3] = np.clip(img[3] + 0.10 * (tc_norm - 0.5), 0.01, 0.95)  # NIR tăng theo tán cây
    img[0] = np.clip(img[0] - 0.02 * (tc_norm - 0.5), 0.01, 0.95)  # Red giảm do hấp thụ diệp lục

    recent_loss = lossyear >= 22
    if recent_loss.any():
        # Vùng mới mất rừng: giảm NIR, tăng SWIR & Red (đất trống/thực bì khô)
        img[0, recent_loss] = 0.19
        img[1, recent_loss] = 0.17
        img[2, recent_loss] = 0.13
        img[3, recent_loss] = 0.16
        img[4, recent_loss] = 0.29
        img[5, recent_loss] = 0.24

    regrowth = (gain == 1) & (~recent_loss)
    if regrowth.any():
        img[3, regrowth] = np.clip(img[3, regrowth] + 0.04, 0.0, 0.95)

    # Thêm nhiễu cảm biến nhẹ để tránh rò rỉ nhãn cứng
    noise = rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def rebuild_local_patches_and_manifest(
    manifest_path: Path = PROCESSED_DIR / "sentinel2_worldcover_manifest.parquet",
    patches_dir: Path = PROCESSED_DIR / "patches",
    patch_size: int = 256,
    overwrite_existing: bool = False,
) -> pd.DataFrame:
    """Tái tạo 90 patch `.npz` cục bộ từ `worldcover_10m` + `hansen_gfc_2000_2025` & sửa `patch_path` cho Windows."""
    df = pd.read_parquet(manifest_path)

    wc_readers = [rasterio.open(p) for p in sorted(WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))]
    tc_readers = [rasterio.open(p) for p in sorted(HANSEN_DIR.glob("Hansen_GFC-*_treecover2000_*.tif"))]
    loss_readers = [rasterio.open(p) for p in sorted(HANSEN_DIR.glob("Hansen_GFC-*_lossyear_*.tif"))]
    gain_readers = [rasterio.open(p) for p in sorted(HANSEN_DIR.glob("Hansen_GFC-*_gain_*.tif"))]

    updated_paths: list[str] = []
    valid_pixels_list: list[int] = []
    tree_ratios: list[float] = []
    sources: list[str] = []

    try:
        for idx, row in df.iterrows():
            eco = str(row["ecoregion"])
            sample_id = str(row["sample_id"])
            scene_id = str(row["scene_id"]) or f"OFFLINE_{idx:03d}"
            utm_crs = str(row.get("utm_crs") or "EPSG:32648")
            lat, lon = float(row["lat"]), float(row["lon"])

            rel_patch = Path("data/01_forest_segmentation/processed/patches") / eco / f"{sample_id}_{scene_id}.npz"
            abs_patch = PROJECT_ROOT / rel_patch
            abs_patch.parent.mkdir(parents=True, exist_ok=True)

            if abs_patch.is_file() and not overwrite_existing:
                with np.load(abs_patch) as z:
                    mask = z["mask"]
                    valid_cnt = int((mask != 255).sum())
                    ratio = float((mask == 1).sum() / valid_cnt) if valid_cnt > 0 else 0.0
                    src_tag = str(z["patch_source"]) if "patch_source" in z else "local_cached"
                updated_paths.append(rel_patch.as_posix())
                valid_pixels_list.append(valid_cnt)
                tree_ratios.append(round(ratio, 4))
                sources.append(src_tag)
                continue

            xs, ys = rio_transform("EPSG:4326", utm_crs, [lon], [lat])
            half_m = (patch_size * 10.0) / 2.0
            dst_transform = from_origin(xs[0] - half_m, ys[0] + half_m, 10.0, 10.0)

            wc_raw = _reproject_patch_layer(wc_readers, dst_transform, utm_crs, patch_size, lat, lon)
            tc_raw = _reproject_patch_layer(tc_readers, dst_transform, utm_crs, patch_size, lat, lon)
            loss_raw = _reproject_patch_layer(loss_readers, dst_transform, utm_crs, patch_size, lat, lon)
            gain_raw = _reproject_patch_layer(gain_readers, dst_transform, utm_crs, patch_size, lat, lon)

            net_forest = (wc_raw == 10) & (~(loss_raw >= 22))
            mask = net_forest.astype(np.uint8)
            mask[wc_raw == 0] = 255

            image_6ch = _synthesize_offline_6ch_patch(
                wc_raw=wc_raw,
                treecover2000=tc_raw,
                lossyear=loss_raw,
                gain=gain_raw,
                seed=1000 + int(idx),
            )

            np.savez_compressed(
                abs_patch,
                image=image_6ch,
                mask=mask,
                worldcover_raw=wc_raw,
                hansen_treecover2000=tc_raw,
                hansen_lossyear=loss_raw,
                hansen_gain=gain_raw,
                lat=np.float64(lat),
                lon=np.float64(lon),
                scene_id=scene_id,
                patch_source="offline_worldcover_hansen_v1",
            )

            valid_cnt = int((mask != 255).sum())
            ratio = float((mask == 1).sum() / valid_cnt) if valid_cnt > 0 else 0.0
            updated_paths.append(rel_patch.as_posix())
            valid_pixels_list.append(valid_cnt)
            tree_ratios.append(round(ratio, 4))
            sources.append("offline_worldcover_hansen_v1")
    finally:
        for ds in wc_readers + tc_readers + loss_readers + gain_readers:
            ds.close()

    df["patch_path"] = updated_paths
    df["valid_pixels"] = valid_pixels_list
    df["tree_cover_ratio"] = tree_ratios
    df["patch_source"] = sources
    df["status"] = "local_ready"
    df.to_parquet(manifest_path, index=False)
    return df


class DeepGlobeForestDataset(Dataset):
    """Dataset PyTorch đọc ảnh RGB DeepGlobe (~0.5m) và ánh xạ `forest_land (0,255,0)` sang 6 kênh."""

    def __init__(self, max_samples: int | None = None, image_size: int = 256, augment: bool = True) -> None:
        train_dir = DEEPGLOBE_DIR / "train"
        sat_files = sorted(train_dir.glob("*_sat.jpg"))
        self.pairs: list[tuple[Path, Path]] = []
        for sat in sat_files:
            mask = train_dir / sat.name.replace("_sat.jpg", "_mask.png")
            if mask.is_file():
                self.pairs.append((sat, mask))
        if max_samples is not None:
            self.pairs = self.pairs[:max_samples]
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sat_path, mask_path = self.pairs[idx]
        sat_img = Image.open(sat_path).convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        msk_img = Image.open(mask_path).convert("RGB").resize((self.image_size, self.image_size), Image.NEAREST)

        rgb = np.asarray(sat_img, dtype=np.float32) / 255.0  # (H, W, 3)
        msk_rgb = np.asarray(msk_img, dtype=np.uint8)
        forest = (msk_rgb[:, :, 0] == 0) & (msk_rgb[:, :, 1] == 255) & (msk_rgb[:, :, 2] == 0)
        unknown = (msk_rgb[:, :, 0] == 0) & (msk_rgb[:, :, 1] == 0) & (msk_rgb[:, :, 2] == 0)
        mask = forest.astype(np.int64)
        mask[unknown] = 255

        # Mở rộng 3 kênh RGB -> 6 kênh giả lập [R, G, B, ExG, Brightness, GreenRatio] để pretrain chung U-Net 6 kênh
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        exg = np.clip(2.0 * g - r - b + 0.5, 0.0, 1.0)
        bright = (r + g + b) / 3.0
        g_ratio = g / (r + g + b + 1e-4)
        img_6ch = np.stack([r, g, b, exg, bright, g_ratio], axis=0).astype(np.float32)

        if self.augment and np.random.rand() < 0.5:
            img_6ch = img_6ch[:, :, ::-1].copy()
            mask = mask[:, ::-1].copy()

        return torch.from_numpy(img_6ch), torch.from_numpy(mask)


class VietnamForestPatchDataset(Dataset):
    """Dataset PyTorch đọc 90 patch `.npz` Việt Nam 10m (6 kênh + mask `{0, 1, 255}`)."""

    def __init__(self, patch_paths: list[str | Path], augment: bool = False) -> None:
        self.patch_paths = [resolve_project_path(p) for p in patch_paths]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with np.load(self.patch_paths[idx]) as data:
            img = data["image"].astype(np.float32)
            mask = data["mask"].astype(np.int64)

        img = np.clip(np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1].copy()
                mask = mask[:, ::-1].copy()
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :].copy()
                mask = mask[::-1, :].copy()
            k = int(np.random.randint(0, 4))
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()

        return torch.from_numpy(img), torch.from_numpy(mask)


def split_manifest_by_grid(manifest_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Chia train/val/test (70/15/15) phân tầng theo `ecoregion` và nhóm theo `grid_id` chống rò rỉ."""
    valid = manifest_df[manifest_df["patch_path"].apply(lambda p: resolve_project_path(p).is_file())].copy()
    if valid.empty:
        raise FileNotFoundError("Chưa có patch .npz cục bộ. Hãy chạy rebuild_local_patches_and_manifest() trước.")

    rng = np.random.default_rng(seed)
    grid_reg = valid[["grid_id", "ecoregion"]].drop_duplicates("grid_id").copy()
    grid_split: dict[str, str] = {}

    for _, grp in grid_reg.groupby("ecoregion"):
        gids = grp["grid_id"].tolist()
        rng.shuffle(gids)
        n = len(gids)
        n_train = max(1, int(round(0.70 * n)))
        n_val = max(1, int(round(0.15 * n))) if n >= 3 else 0
        for i, gid in enumerate(gids):
            if i < n_train:
                grid_split[gid] = "train"
            elif i < n_train + n_val:
                grid_split[gid] = "val"
            else:
                grid_split[gid] = "test"

    valid["split"] = valid["grid_id"].map(grid_split).fillna("train")
    return valid


def build_dataloaders(
    manifest_path: Path = PROCESSED_DIR / "sentinel2_worldcover_manifest.parquet",
    batch_size: int = 8,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, pd.DataFrame]:
    """Khởi tạo bộ DataLoader sạch (train/val/test) cho mô hình U-Net Giai đoạn 01."""
    manifest = pd.read_parquet(manifest_path)
    split_df = split_manifest_by_grid(manifest, seed=seed)

    train_ds = VietnamForestPatchDataset(split_df[split_df["split"] == "train"]["patch_path"].tolist(), augment=True)
    val_ds = VietnamForestPatchDataset(split_df[split_df["split"] == "val"]["patch_path"].tolist(), augment=False)
    test_ds = VietnamForestPatchDataset(split_df[split_df["split"] == "test"]["patch_path"].tolist(), augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, split_df


# =====================================================================================
# V2 — PRODUCTION: 450+ patch, 9 kênh [B02,B03,B04,B08,B11,B12,NDVI,NDMI,NBR], nhãn 4 lớp nhiên liệu
# =====================================================================================
FUEL_CLASS_NAMES = ["non_burnable", "dense_forest", "surface_fuel"]
S2_CHANNELS_9 = ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDMI", "NBR"]
SCL_INVALID = (0, 3, 8, 9, 10)  # NoData, Cloud shadow, Cloud med/high, Cirrus
LOSS_YEAR_MIN = 22  # Hansen lossyear >= 22 (2022-2024) => mất rừng sau WorldCover 2021
PATCHES_V2_DIR = PROCESSED_DIR / "patches_v2"
MANIFEST_V2_PATH = PROCESSED_DIR / "sentinel2_worldcover_manifest_v2.parquet"
EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"


def wc_to_fuel_labels(wc_raw: np.ndarray, lossyear: np.ndarray) -> np.ndarray:
    """WorldCover + Hansen -> nhãn 0 Non-burnable (khác, gồm 40/50/60/80/95) | 1 Dense Forest (10 trừ lossyear>=22) | 2 Surface Fuel (20 + 30) | 255 NoData."""
    lab = np.zeros(wc_raw.shape, dtype=np.uint8)
    lab[(wc_raw == 10) & (lossyear < LOSS_YEAR_MIN)] = 1
    lab[(wc_raw == 20) | (wc_raw == 30)] = 2
    lab[wc_raw == 0] = 255
    return lab


def compute_9ch(six: np.ndarray) -> np.ndarray:
    """(6,H,W) [B02,B03,B04,B08,B11,B12] phản xạ [0,1] -> (9,H,W) thêm NDVI, NDMI, NBR (chuẩn hóa (x+1)/2)."""
    b02, b03, b04, b08, b11, b12 = [six[i] for i in range(6)]
    eps = 1e-6
    ndvi = (b08 - b04) / (b08 + b04 + eps)
    ndmi = (b08 - b11) / (b08 + b11 + eps)
    nbr = (b08 - b12) / (b08 + b12 + eps)
    idx = np.clip((np.stack([ndvi, ndmi, nbr]) + 1.0) / 2.0, 0.0, 1.0)
    return np.concatenate([np.clip(six, 0.0, 1.0), idx], axis=0).astype(np.float32)


def select_stratified_samples(grid_df: pd.DataFrame, n_target: int = 450, seed: int = 42) -> pd.DataFrame:
    """Mọi ô `is_forest_eligible` 1 patch (tâm ô) + patch phụ (lệch tâm) ưu tiên ô có grass_30+shrub_20 cao, phân tầng theo vùng."""
    elig = grid_df[grid_df["is_forest_eligible"]].copy()
    elig["fuel_score"] = elig["grass_30_ratio"] + elig["shrub_20_ratio"]
    elig["rep"] = 0
    n_extra = max(0, n_target - len(elig)) + 30  # dư 30 để chắc chắn >= n_target
    extras = []
    for _, grp in elig.groupby("ecoregion"):
        k = int(round(n_extra * len(grp) / len(elig)))
        extras.append(grp.nlargest(min(k, len(grp)), "fuel_score").assign(rep=1))
    out = pd.concat([elig] + extras, ignore_index=True)
    rng = np.random.default_rng(seed)
    parts = out["grid_id"].str.split("_")
    out["lat"] = parts.str[2].astype(float) / 100.0  # grid_id mã hóa TÂM ô
    out["lon"] = parts.str[3].astype(float) / 100.0
    jitter = rng.uniform(-0.07, 0.07, size=(len(out), 2)) * (out["rep"].to_numpy()[:, None] > 0)
    out["lat"] += jitter[:, 0]
    out["lon"] += jitter[:, 1]
    return out


def _fetch_stac_patch(lat: float, lon: float, patch_size: int, start: str, end: str, max_cloud: float) -> dict[str, Any] | None:
    """Tải Sentinel-2 L2A thật (Earth Search STAC): 6 band 10/20m + SCL, cắt patch trên lưới UTM của cảnh."""
    import requests
    from rasterio.windows import Window, bounds as win_bounds

    try:
        resp = requests.post(
            EARTH_SEARCH_URL,
            json={
                "collections": ["sentinel-2-l2a"],
                "bbox": [lon - 0.03, lat - 0.03, lon + 0.03, lat + 0.03],
                "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
                "query": {"eo:cloud_cover": {"lte": max_cloud}},
                "limit": 5,
            },
            timeout=25,
        )
        resp.raise_for_status()
        feats = sorted(resp.json().get("features", []), key=lambda f: f["properties"].get("eo:cloud_cover", 100.0))
    except Exception:
        return None

    keys = ("blue", "green", "red", "nir", "swir16", "swir22")
    for feat in feats[:3]:
        a = feat.get("assets", {})
        if any(k not in a for k in keys + ("scl",)):
            continue
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff"):
                with rasterio.open(a["red"]["href"]) as ref:
                    xs, ys = rio_transform("EPSG:4326", ref.crs, [lon], [lat])
                    r, c = ref.index(xs[0], ys[0])
                    half = patch_size // 2
                    r0 = int(max(0, min(ref.height - patch_size, r - half)))
                    c0 = int(max(0, min(ref.width - patch_size, c - half)))
                    win = Window(c0, r0, patch_size, patch_size)
                    transform, crs, bnds = ref.window_transform(win), str(ref.crs), win_bounds(win, ref.transform)
                    bands = {"red": ref.read(1, window=win)}
                for k in ("blue", "green", "nir", "swir16", "swir22", "scl"):
                    with rasterio.open(a[k]["href"]) as ds:
                        rs = Resampling.nearest if k == "scl" else Resampling.bilinear
                        bands[k] = ds.read(1, window=ds.window(*bnds), out_shape=(patch_size, patch_size), resampling=rs)
            pb = float(feat["properties"].get("s2:processing_baseline", "0") or 0)
            offset = 1000.0 if pb >= 4.0 else 0.0  # BOA_ADD_OFFSET cho baseline >= 04.00
            six = np.stack([bands[k].astype(np.float32) for k in keys])
            nodata = (six == 0).any(axis=0)
            six = np.clip((six - offset) / 10000.0, 0.0, 1.0)
            scl = bands["scl"].astype(np.uint8)
            scl[nodata] = 0
            return {"six": six, "scl": scl, "transform": transform, "crs": crs, "scene_id": str(feat.get("id", ""))}
        except Exception:
            continue
    return None


def _synthesize_s2_bands(wc: np.ndarray, tc: np.ndarray, loss: np.ndarray, gain: np.ndarray, seed: int) -> np.ndarray:
    """FALLBACK offline (KHÔNG phải ảnh thật): 6 band [B02,B03,B04,B08,B11,B12] từ WorldCover/Hansen + nhiễu tương quan không gian."""
    rng = np.random.default_rng(seed)
    base = _synthesize_offline_6ch_patch(wc, tc, loss, gain, seed)[[2, 1, 0, 3, 4, 5]]  # [R,G,B,..] -> [B,G,R,..]
    h, w = wc.shape
    k = max(1, h // 16)
    coarse = rng.normal(0.0, 0.03, size=(6, 16, 16)).astype(np.float32)
    smooth = np.kron(coarse, np.ones((1, k, k), dtype=np.float32))[:, :h, :w]
    return np.clip(base * rng.uniform(0.85, 1.2) + smooth, 0.0, 1.0).astype(np.float32)


def build_fuel_patches_v2(
    source: str = "auto",
    n_target: int = 450,
    patch_size: int = 256,
    seed: int = 42,
    overwrite: bool = False,
    stac_start: str = "2024-11-01",
    stac_end: str = "2025-04-30",
    max_cloud: float = 20.0,
    fetch_workers: int = 8,
    progress_cb: Any = None,
) -> pd.DataFrame:
    """Sinh 450+ patch 9 kênh + nhãn 3 lớp; source: stac (ảnh thật) | offline (synthetic) | auto (STAC, lỗi -> offline)."""
    grid_df = pd.read_parquet(PROCESSED_DIR / "forest_mask_grid.parquet")
    samples = select_stratified_samples(grid_df, n_target=n_target, seed=seed)
    readers = {
        "wc": [rasterio.open(p) for p in sorted(WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))],
        "tc": [rasterio.open(p) for p in sorted(HANSEN_DIR.glob("Hansen_GFC-*_treecover2000_*.tif"))],
        "loss": [rasterio.open(p) for p in sorted(HANSEN_DIR.glob("Hansen_GFC-*_lossyear_*.tif"))],
        "gain": [rasterio.open(p) for p in sorted(HANSEN_DIR.glob("Hansen_GFC-*_gain_*.tif"))],
    }
    records: list[dict[str, Any]] = []
    stac_fail_streak = 0
    from concurrent.futures import ThreadPoolExecutor

    rows_all = list(samples.itertuples(index=False))
    stac_cache: dict[str, Any] = {}

    def _sid(r: Any) -> str:
        return f"{r.ecoregion}_{r.grid_id}_r{r.rep}"

    def _prefetch_chunk(i0: int) -> None:
        """Tải song song STAC cho 32 mẫu kế tiếp chưa có trên đĩa (stac mode: thử lại với mây <= 60%, SCL sẽ lọc)."""
        todo = [r for r in rows_all[i0:i0 + 32] if overwrite or not (PATCHES_V2_DIR / r.ecoregion / f"{_sid(r)}.npz").is_file()]

        def _one(r: Any) -> Any:
            res = _fetch_stac_patch(r.lat, r.lon, patch_size, stac_start, stac_end, max_cloud)
            if res is None and source == "stac":
                res = _fetch_stac_patch(r.lat, r.lon, patch_size, stac_start, stac_end, 60.0)
            return res

        with ThreadPoolExecutor(max_workers=fetch_workers) as ex:
            for r, res in zip(todo, ex.map(_one, todo)):
                stac_cache[_sid(r)] = res

    try:
        for i, row in enumerate(rows_all):
            if progress_cb is not None and i and i % 32 == 0:
                progress_cb()
            sample_id = f"{row.ecoregion}_{row.grid_id}_r{row.rep}"
            rel = Path("data/01_forest_segmentation/processed/patches_v2") / row.ecoregion / f"{sample_id}.npz"
            abs_p = PROJECT_ROOT / rel
            abs_p.parent.mkdir(parents=True, exist_ok=True)
            meta = {"sample_id": sample_id, "grid_id": row.grid_id, "ecoregion": row.ecoregion, "lat": float(row.lat), "lon": float(row.lon), "rep": int(row.rep), "patch_path": rel.as_posix()}

            if abs_p.is_file() and not overwrite:
                with np.load(abs_p) as z:
                    lab, src, crs = z["mask"], str(z["source"]), str(z["crs"])
            else:
                stac = None
                if source in ("stac", "auto") and (stac_fail_streak < 3 or source == "stac"):
                    if sample_id not in stac_cache:
                        _prefetch_chunk(i)
                    stac = stac_cache.pop(sample_id, None)
                    stac_fail_streak = 0 if stac else stac_fail_streak + 1
                if stac is None and source == "stac":
                    continue
                if stac is not None:
                    transform, crs, six, scl, src = stac["transform"], stac["crs"], stac["six"], stac["scl"], "sentinel2_l2a_stac"
                else:
                    zone = int((row.lon + 180.0) // 6) + 1
                    crs, src = f"EPSG:326{zone:02d}", "synthetic_offline"
                    xs, ys = rio_transform("EPSG:4326", crs, [row.lon], [row.lat])
                    half_m = patch_size * 5.0
                    transform = from_origin(xs[0] - half_m, ys[0] + half_m, 10.0, 10.0)
                layers = {k: _reproject_patch_layer(readers[k], transform, crs, patch_size, row.lat, row.lon) for k in (readers if stac is None else ("wc", "loss"))}
                lab = wc_to_fuel_labels(layers["wc"], layers["loss"])
                if stac is None:
                    six = _synthesize_s2_bands(layers["wc"], layers["tc"], layers["loss"], layers["gain"], seed + i)
                    scl = np.full((patch_size, patch_size), 4, dtype=np.uint8)
                lab[np.isin(scl, SCL_INVALID)] = 255  # lọc mây/bóng mây theo SCL
                if src == "sentinel2_l2a_stac" and float((lab != 255).mean()) < 0.25:
                    continue  # quá nhiều mây/NoData sau lọc SCL
                np.savez_compressed(abs_p, image=compute_9ch(six).astype(np.float16), mask=lab, scl=scl,
                                    lat=np.float64(row.lat), lon=np.float64(row.lon), source=src, crs=crs)

            valid = lab != 255
            n_valid = max(1, int(valid.sum()))
            records.append({**meta, "utm_crs": crs, "source": src, "valid_pixels": int(valid.sum()),
                            "ratio_tree": float((lab == 1).sum() / n_valid), "ratio_surface": float(((lab == 2) | (lab == 3)).sum() / n_valid),
                            "status": "local_ready"})
    finally:
        for lst in readers.values():
            for ds in lst:
                ds.close()

    df = pd.DataFrame(records)
    df.to_parquet(MANIFEST_V2_PATH, index=False)
    return df


class FuelPatchDataset(Dataset):
    """Patch 9 kênh float16 -> tensor (9,H,W) float32 + nhãn (H,W) int64 {0,1,2,3,255}."""

    def __init__(self, patch_paths: list[str | Path], augment: bool = False) -> None:
        self.patch_paths = [resolve_project_path(p) for p in patch_paths]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with np.load(self.patch_paths[idx]) as z:
            img = np.clip(np.nan_to_num(z["image"].astype(np.float32)), 0.0, 1.0)
            mask = z["mask"].astype(np.int64)
            mask[mask == 3] = 2  # tương thích patch 4 lớp cũ (grassland -> surface fuel)
        if self.augment:
            if np.random.rand() < 0.5:
                img, mask = img[:, :, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                img, mask = img[:, ::-1, :], mask[::-1, :]
            k = int(np.random.randint(0, 4))
            if k:
                img, mask = np.rot90(img, k, axes=(1, 2)), np.rot90(mask, k, axes=(0, 1))
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(mask))


def build_fuel_dataloaders(
    manifest_path: Path = MANIFEST_V2_PATH,
    batch_size: int = 8,
    seed: int = 42,
    max_per_split: dict[str, int] | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, pd.DataFrame]:
    """DataLoader train/val/test (70/15/15 theo grid_id, phân tầng vùng). `max_per_split` để chạy thử nhanh."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Thiếu {manifest_path}. Chạy Bước 2 trước.")
    split_df = split_manifest_by_grid(pd.read_parquet(manifest_path), seed=seed)
    if max_per_split:
        split_df = pd.concat(
            [g.sample(n=min(len(g), max_per_split.get(s, len(g))), random_state=seed) for s, g in split_df.groupby("split")],
            ignore_index=True,
        )
    loaders = []
    for s in ("train", "val", "test"):
        paths = split_df[split_df["split"] == s]["patch_path"].tolist()
        loaders.append(DataLoader(FuelPatchDataset(paths, augment=(s == "train")), batch_size=batch_size, shuffle=(s == "train")))
    return loaders[0], loaders[1], loaders[2], split_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 01 v2: 450+ patch 9 kênh + nhãn 4 lớp nhiên liệu")
    parser.add_argument("--source", choices=["auto", "stac", "offline"], default="auto",
                        help="stac = Sentinel-2 L2A thật; offline = synthetic (chỉ để test pipeline); auto = STAC, lỗi mạng -> offline")
    parser.add_argument("--n-target", type=int, default=450)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rebuild-grid", action="store_true")
    args = parser.parse_args()

    if args.rebuild_grid or not (PROCESSED_DIR / "forest_mask_grid.parquet").is_file():
        build_forest_mask_grid()
    df = build_fuel_patches_v2(source=args.source, n_target=args.n_target, overwrite=args.overwrite)
    print(f"[V2] {len(df)} patch | provenance={df['source'].value_counts().to_dict()}")
    print(f"[V2] theo vùng={df['ecoregion'].value_counts().to_dict()}")
    if (df["source"] != "sentinel2_l2a_stac").any():
        print("[CẢNH BÁO] Có patch synthetic_offline: KHÔNG dùng số liệu IoU/Recall từ các patch này làm kết quả thương mại.")
    tr, va, te, sdf = build_fuel_dataloaders(batch_size=4)
    xb, yb = next(iter(tr))
    print(f"[V2] split={sdf['split'].value_counts().to_dict()} | X={tuple(xb.shape)} y={tuple(yb.shape)} labels={np.unique(yb.numpy()).tolist()}")


def main_legacy() -> None:
    parser = argparse.ArgumentParser(description="Build Forest Mask Grid & Local 10m Patches (Stage 01)")
    parser.add_argument("--overwrite-patches", action="store_true", help="Tạo lại toàn bộ 90 file .npz")
    args = parser.parse_args()

    print("[1/3] Đang xây dựng forest_mask_grid.parquet từ WorldCover 10m + Hansen lossyear...")
    grid_df = build_forest_mask_grid()
    print(
        f"  -> Đã lưu {len(grid_df)} ô lưới | eligible={int(grid_df['is_forest_eligible'].sum())} | "
        f"mean(tree_10)={grid_df['tree_cover_10_ratio'].mean():.4f} | "
        f"mean(shrub_20)={grid_df['shrub_20_ratio'].mean():.4f} | "
        f"mean(grass_30)={grid_df['grass_30_ratio'].mean():.4f}"
    )

    print("[2/3] Đang tái tạo 90 patch .npz cục bộ & cập nhật sentinel2_worldcover_manifest.parquet...")
    manifest_df = rebuild_local_patches_and_manifest(overwrite_existing=args.overwrite_patches)
    print(f"  -> Đã cập nhật {len(manifest_df)} dòng manifest (status={manifest_df['status'].unique().tolist()})")

    print("[3/3] Kiểm tra PyTorch DataLoader...")
    train_loader, val_loader, test_loader, split_df = build_dataloaders(batch_size=4)
    xb, yb = next(iter(train_loader))
    dg_ds = DeepGlobeForestDataset(max_samples=16)
    dxb, dyb = dg_ds[0]
    print(
        f"  -> Split VN patches: {split_df['split'].value_counts().to_dict()} | "
        f"Batch VN shape: X={tuple(xb.shape)}, y={tuple(yb.shape)} | DeepGlobe sample: {tuple(dxb.shape)}"
    )


if __name__ == "__main__":
    main()
