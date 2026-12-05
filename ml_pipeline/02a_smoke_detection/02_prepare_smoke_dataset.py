"""Bước 2 (Giai đoạn 02): Chuẩn hóa Dataset Khói/Lửa & Hard Negatives.

Nhiệm vụ chính:
1. Chuẩn hóa nhãn thống nhất (`0: smoke`, `1: fire`) từ `raw/fasdd/data.yaml` (gốc đang để `0: fire, 1: smoke`).
2. Sửa đường dẫn tuyệt đối cũ sang đường dẫn tương thích cả Windows local và Modal Linux container (`/app`).
3. Chuẩn hóa manifest FIgLib (`figlib_normalized_manifest.parquet`) và tạo danh sách **Hard Negatives**
   (mây trắng, sương mù núi cao, ánh nắng chiều) với file nhãn `.txt` rỗng để giảm báo động giả.
4. Nếu `raw/fasdd/images/` đang trống trên máy local, tự động sinh tập mini chuẩn hóa + Hard Negatives
   tại `data/02a_smoke_detection/processed/fasdd_unified/` để kiểm thử pipeline end-to-end offline.

Chạy trên Windows PowerShell:
    python ml_pipeline/02a_smoke_detection/02_prepare_smoke_dataset.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_STAGE_DIR = PROJECT_ROOT / "data" / "02a_smoke_detection"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
UNIFIED_DIR = PROCESSED_DIR / "fasdd_unified"
CLASSIFIER_DIR = PROCESSED_DIR / "classifier_samples"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

UNIFIED_NAMES = {0: "smoke", 1: "fire"}
HARD_NEG_CATEGORIES = ("thick_cloud", "mountain_fog", "sunset_glare", "clear_forest_canopy")


def resolve_project_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _remap_yolo_label_lines(lines: list[str], swap_0_1: bool) -> list[str]:
    out: list[str] = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if swap_0_1 and cls_id in (0, 1):
            cls_id = 1 - cls_id  # 0:fire -> 1:fire, 1:smoke -> 0:smoke
        out.append(f"{cls_id} " + " ".join(parts[1:5]))
    return out


def _draw_synthetic_sample(kind: str, seed: int, size: int = 320) -> tuple[np.ndarray, list[str]]:
    """Sinh ảnh mẫu kiểm thử offline (smoke, fire hoặc hard negative) khi local chưa tải FASDD."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Nền trời + tán rừng xanh sẫm
    img[: size // 2, :] = (205, 175, 145)  # BGR sky
    img[size // 2 :, :] = (40, 85, 35)     # BGR forest
    img = np.clip(img.astype(np.int16) + rng.integers(-12, 13, size=img.shape), 0, 255).astype(np.uint8)

    labels: list[str] = []
    cx, cy = float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.35, 0.65))
    bw, bh = float(rng.uniform(0.14, 0.28)), float(rng.uniform(0.16, 0.30))
    px, py = int(cx * size), int(cy * size)
    rx, ry = max(12, int(bw * size / 2)), max(12, int(bh * size / 2))

    if kind == "smoke":
        overlay = img.copy()
        cv2.ellipse(overlay, (px, py), (rx, ry), 0, 0, 360, (195, 195, 200), -1)
        img = cv2.addWeighted(overlay, 0.72, img, 0.28, 0)
        labels.append(f"0 {cx:.4f} {cy:.4f} {bw:.4f} {bh:.4f}")
    elif kind == "fire":
        overlay = img.copy()
        cv2.ellipse(overlay, (px, py), (rx, ry), 0, 0, 360, (20, 120, 250), -1)
        img = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)
        labels.append(f"1 {cx:.4f} {cy:.4f} {bw:.4f} {bh:.4f}")
    elif kind == "thick_cloud":
        cv2.ellipse(img, (px, int(size * 0.22)), (rx + 18, ry // 2 + 8), 0, 0, 360, (245, 245, 245), -1)
    elif kind == "mountain_fog":
        overlay = img.copy()
        cv2.rectangle(overlay, (0, int(size * 0.42)), (size, int(size * 0.65)), (225, 225, 230), -1)
        img = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)
    elif kind == "sunset_glare":
        cv2.circle(img, (px, int(size * 0.28)), 28, (90, 185, 255), -1)
    return img, labels


def prepare_unified_fasdd_and_hard_negatives(
    n_hard_neg_train: int = 24,
    n_hard_neg_val: int = 8,
    min_local_train_if_empty: int = 32,
) -> dict[str, Any]:
    """Chuẩn hóa bộ YOLO (`0: smoke, 1: fire`), sửa `data.yaml` đa nền tảng và bổ sung Hard Negatives."""
    raw_fasdd = RAW_DIR / "fasdd"
    raw_yaml = yaml.safe_load((raw_fasdd / "data.yaml").read_text(encoding="utf-8")) if (raw_fasdd / "data.yaml").is_file() else {}
    raw_names = raw_yaml.get("names", {})
    swap_0_1 = str(raw_names.get(0, "")).lower() == "fire" and str(raw_names.get(1, "")).lower() == "smoke"

    copied_real = 0
    for split in ("train", "val", "test"):
        out_img_dir = UNIFIED_DIR / "images" / split
        out_lbl_dir = UNIFIED_DIR / "labels" / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        src_img_dir = raw_fasdd / "images" / split
        src_lbl_dir = raw_fasdd / "labels" / split
        if src_img_dir.is_dir():
            for img_p in src_img_dir.iterdir():
                if not (img_p.is_file() and img_p.suffix.lower() in IMG_EXTS):
                    continue
                shutil.copy2(img_p, out_img_dir / img_p.name)
                lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
                lines = lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines() if lbl_p.is_file() else []
                remapped = _remap_yolo_label_lines(lines, swap_0_1=swap_0_1)
                (out_lbl_dir / f"{img_p.stem}.txt").write_text("\n".join(remapped), encoding="utf-8")
                copied_real += 1

    # Nếu raw/fasdd/images trống trên local -> sinh mini dataset + hard negatives để test pipeline offline
    synthetic_pos = 0
    if copied_real == 0:
        counts = {"train": min_local_train_if_empty, "val": 10, "test": 10}
        for s_idx, (split, cnt) in enumerate(counts.items()):
            for i in range(cnt):
                kind = "smoke" if i % 2 == 0 else "fire"
                img, lbls = _draw_synthetic_sample(kind, seed=100 * s_idx + i)
                stem = f"syn_{split}_{i:03d}_{kind}"
                cv2.imwrite(str(UNIFIED_DIR / "images" / split / f"{stem}.jpg"), img)
                (UNIFIED_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lbls), encoding="utf-8")
                synthetic_pos += 1

    # Bổ sung Hard Negatives (file .txt rỗng cho YOLO, has_smoke=0 cho classifier)
    hn_rows: list[dict[str, Any]] = []
    for split, n_hn in (("train", n_hard_neg_train), ("val", n_hard_neg_val)):
        for i in range(n_hn):
            cat = HARD_NEG_CATEGORIES[i % len(HARD_NEG_CATEGORIES)]
            img, _ = _draw_synthetic_sample(cat, seed=5000 + (0 if split == "train" else 500) + i)
            stem = f"hardneg_{split}_{i:03d}_{cat}"
            rel_img = Path("data/02a_smoke_detection/processed/fasdd_unified/images") / split / f"{stem}.jpg"
            cv2.imwrite(str(PROJECT_ROOT / rel_img), img)
            (UNIFIED_DIR / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")
            hn_rows.append(
                {
                    "sample_id": stem,
                    "split": split,
                    "category": cat,
                    "has_smoke": 0,
                    "image_path": rel_img.as_posix(),
                    "source": "hard_negative_synthetic",
                }
            )

    hn_df = pd.DataFrame(hn_rows)
    hn_df.to_parquet(PROCESSED_DIR / "hard_negatives_manifest.parquet", index=False)

    # Ghi data.yaml với đường dẫn tương đối từ PROJECT_ROOT (tương thích cả Windows & Modal /app)
    unified_yaml = {
        "path": UNIFIED_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": UNIFIED_NAMES,
    }
    yaml_out = UNIFIED_DIR / "data.yaml"
    yaml_out.write_text(yaml.safe_dump(unified_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "yaml_path": yaml_out.relative_to(PROJECT_ROOT).as_posix(),
        "swap_0_1_applied": swap_0_1,
        "copied_real_images": copied_real,
        "synthetic_positive_images": synthetic_pos,
        "hard_negatives_total": len(hn_df),
        "data_provenance": "real_fasdd" if copied_real > 0 else "synthetic_local_smoke_test",
    }


def prepare_figlib_and_classifier_manifest() -> pd.DataFrame:
    """Chuẩn hóa đường dẫn `figlib_manifest.parquet` + ghép Hard Negatives cho ConvNeXt classifier."""
    raw_man = RAW_DIR / "figlib" / "figlib_manifest.parquet"
    df = pd.read_parquet(raw_man) if raw_man.is_file() else pd.DataFrame()
    if not df.empty:
        df = df.copy()
        df["local_path"] = df["local_path"].fillna("").astype(str).apply(
            lambda p: Path(p).as_posix() if p else ""
        )
        df["is_hard_negative"] = (df["offset_sec"] < 0).astype(bool)
        df.to_parquet(PROCESSED_DIR / "figlib_normalized_manifest.parquet", index=False)

    # Tạo tập ảnh mẫu chuẩn hóa cho ConvNeXt (lấy từ fasdd_unified + hard_negatives nếu figlib chưa tải)
    cls_rows: list[dict[str, Any]] = []
    for split in ("train", "val"):
        img_dir = UNIFIED_DIR / "images" / split
        lbl_dir = UNIFIED_DIR / "labels" / split
        for p in sorted(img_dir.glob("*.jpg")):
            lbl_p = lbl_dir / f"{p.stem}.txt"
            txt = lbl_p.read_text(encoding="utf-8").strip() if lbl_p.is_file() else ""
            has_smoke = 1 if txt else 0
            cls_rows.append(
                {
                    "sample_id": p.stem,
                    "split": split,
                    "has_smoke": has_smoke,
                    "is_hard_negative": "hardneg_" in p.stem,
                    "image_path": p.relative_to(PROJECT_ROOT).as_posix(),
                }
            )
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_parquet(PROCESSED_DIR / "smoke_classifier_manifest.parquet", index=False)
    return cls_df


def build_smoke_fusion_feature_schema(records: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    """Chuẩn hóa bảng đặc trưng đầu ra `(grid_id, timestamp)` ghép nối vào Nhánh 01 & Nhánh 05."""
    cols = ["grid_id", "timestamp", "smoke_prob_max", "fire_prob_max", "smoke_confidence_area", "persistence_frames"]
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(records)[cols].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for c in ("smoke_prob_max", "fire_prob_max", "smoke_confidence_area"):
        df[c] = df[c].astype(np.float32).clip(0.0, 1.0)
    df["persistence_frames"] = df["persistence_frames"].astype(np.int32)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage 02 Smoke Detection Dataset")
    parser.add_argument("--hard-neg-train", type=int, default=24)
    parser.add_argument("--hard-neg-val", type=int, default=8)
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    yolo_info = prepare_unified_fasdd_and_hard_negatives(
        n_hard_neg_train=args.hard_neg_train,
        n_hard_neg_val=args.hard_neg_val,
    )
    cls_df = prepare_figlib_and_classifier_manifest()
    print("[YOLO Unified]", yolo_info)
    print(f"[Classifier Manifest] rows={len(cls_df)} | has_smoke={cls_df['has_smoke'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
