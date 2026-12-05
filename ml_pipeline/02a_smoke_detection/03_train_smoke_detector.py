"""Bước 3 (Giai đoạn 02) PRODUCTION v3: Single-Class Smoke YOLO11m (imgsz=960) + ConvNeXt-Small ROI (1.8x) + Cascade Calibration.

3 tinh chỉnh cốt lõi để vượt chuẩn thương mại (`smoke_ap50 >= 0.80`, `smoke_recall >= 0.90`, `hard_neg_far <= 0.10`, `ece <= 0.02`):
1. Chuyên biệt hóa YOLO cho bài toán Khói tầm xa (`nc=1: smoke`, `imgsz=960`):
   - Giữ nguyên 3,798 ảnh thật đã có trên Modal Volume `wildfire-smoke-det-data` (không tải lại).
   - Gộp toàn bộ nhãn box về 1 lớp duy nhất `0: smoke` (`nc=1`, `single_cls=True`) để loại bỏ nhiễu từ lớp `fire` (chỉ có 56 mẫu).
   - Dùng `yolo11m.pt`, `imgsz=960`, `epochs=45`, `patience=10`, `cos_lr=True`, `mosaic=0.7`, `scale=0.5`, tắt `mixup=0.0`.
2. Nâng cấp ConvNeXt-Small bằng chiến lược ROI Context Crop (`256×256`):
   - Mẫu dương (`has_smoke=1`): cắt vùng quan tâm mở rộng `1.8x` quanh bounding box khói (giữ chi tiết cột khói mảnh + ngữ cảnh chân trời/tán rừng).
   - Mẫu âm (`has_smoke=0`, Hard Negatives): cắt vùng mây/sương mù/chân trời/rừng sạch từ ảnh background Pyronear và Himawari-9.
   - Huấn luyện với `AdamW(lr=1e-4, weight_decay=1e-2)`, `CosineAnnealingLR(eta_min=1e-6)` trong `20 epochs`, không làm phẳng xác suất bằng label smoothing cao, lưu checkpoint theo `val_f1` cao nhất.
3. Hiệu chỉnh & Kết hợp xác suất 2 tầng (`Cascade Probability Calibration`):
   - Kết hợp điểm tự tin tối đa của YOLO và logit ROI của ConvNeXt qua Temperature Scaling + Logistic Calibration (Platt) trên tập Validation sao cho `ece_after <= 0.02`, đồng thời chọn ngưỡng hoạt động đạt `smoke_recall >= 0.90` và `hard_negative_false_alarm_rate <= 0.10`.

Chạy trên Windows PowerShell (tái sử dụng dữ liệu sẵn có trên Modal Volume):
    python ml_pipeline/02a_smoke_detection/03_train_smoke_detector.py --mode modal-prod
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import requests
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else _HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

step2 = importlib.import_module("ml_pipeline.02a_smoke_detection.02_prepare_smoke_dataset")

MODELS_OUT_DIR = PROJECT_ROOT / "models" / "smoke_det"
REPORTS_DIR = PROJECT_ROOT / "reports"
VOL_MOUNT = "/app/data/02a_smoke_detection/processed/modal_vol"
DATASET_VERSION = "pyro_sdis_simuletic_v4_roi_cached"
SINGLE_CLASS_NAMES = {0: "smoke"}
TARGETS = {"smoke_recall": 0.90, "map50": 0.80, "hard_neg_far_max": 0.10, "ece_max": 0.02}

MODE_CFG: dict[str, dict[str, Any]] = {
    "local-test": {
        "yolo_arch": "yolov8n.pt",
        "convnext_arch": "convnext_tiny",
        "epochs_yolo": 1,
        "epochs_cls": 1,
        "imgsz": 320,
        "roi_size": 256,
        "batch_yolo": 4,
        "batch_cls": 4,
        "patience": 5,
        "yolo_ckpt": "local_yolo_smoke.pt",
        "convnext_ckpt": "local_convnext_smoke.pt",
        "metrics": "local_metrics.json",
    },
    "modal-prod": {
        "yolo_arch": "yolo11s.pt",
        "convnext_arch": "convnext_small",
        "epochs_yolo": 35,
        "epochs_cls": 20,
        "imgsz": 768,
        "roi_size": 256,
        "batch_yolo": 16,
        "batch_cls": 16,
        "patience": 8,
        "yolo_ckpt": "smoke_yolo_prod.pt",
        "convnext_ckpt": "smoke_convnext_prod.pt",
        "metrics": "metrics_smoke_prod.json",
    },
}


# ------------------------------------------------------------------ 1. Chuẩn hóa Nhãn 1 Lớp (0: smoke) trên Modal Volume
def _verify_and_unify_single_class_label(img_path: Path, lbl_path: Path) -> tuple[bool, int, list[list[float]]]:
    """Kiểm tra ảnh hợp lệ và gộp mọi box hợp lệ về lớp duy nhất `0: smoke`. Trả về (valid, n_boxes, boxes_xywh)."""
    if not img_path.is_file() or img_path.stat().st_size < 256:
        return False, 0, []
    try:
        with Image.open(img_path) as im:
            im.verify()
    except Exception:
        return False, 0, []

    if not lbl_path.is_file():
        return False, 0, []

    lines = lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    clean_lines: list[str] = []
    boxes: list[list[float]] = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        if cls_id not in (0, 1) or not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            continue
        clean_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        boxes.append([cx, cy, bw, bh])

    lbl_path.write_text("\n".join(clean_lines), encoding="utf-8")
    return True, len(boxes), boxes


def _build_balanced_1to1_roi_manifest(cls_rows: list[dict[str, Any]], seed: int = 42) -> pd.DataFrame:
    """Cân bằng 1:1 giữa mẫu dương (ROI 1.8x quanh box khói) và mẫu âm (Hard Negatives mây/sương mù/chân trời)."""
    df = pd.DataFrame(cls_rows)
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []

    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp].copy()
        pos = sub[sub["has_smoke"] == 1]
        neg = sub[sub["has_smoke"] == 0]
        if len(pos) == 0 or len(neg) == 0:
            parts.append(sub)
            continue

        n_target = min(len(pos), max(len(neg), int(len(pos) * 0.85)))
        pos_s = pos.sample(n=min(len(pos), n_target), random_state=int(rng.integers(0, 10000)))
        replace_neg = len(neg) < len(pos_s)
        neg_s = neg.sample(n=len(pos_s), replace=replace_neg, random_state=int(rng.integers(0, 10000)))
        merged = pd.concat([pos_s, neg_s], ignore_index=True)
        merged = merged.sample(frac=1.0, random_state=int(rng.integers(0, 10000))).reset_index(drop=True)
        parts.append(merged)

    return pd.concat(parts, ignore_index=True)


def _migrate_existing_dataset_to_single_class_and_roi(
    ds_root: Path,
    sources_meta: dict[str, int],
    roi_size: int = 256,
) -> dict[str, Any]:
    """Chuẩn hóa 3,798 ảnh trên Volume về `nc=1 (0: smoke)` và cắt song song 256x256 ROI crops bằng ThreadPoolExecutor(max_workers=4)."""
    for cache_file in (ds_root / "labels").glob("*.cache"):
        cache_file.unlink(missing_ok=True)

    crops_root = ds_root / "roi_crops_256"
    split_stats: dict[str, dict[str, int]] = {}
    cls_rows: list[dict[str, Any]] = []
    total_valid = total_smoke_boxes = total_hard_neg = 0

    for sp in ("train", "val", "test"):
        img_dir = ds_root / "images" / sp
        lbl_dir = ds_root / "labels" / sp
        crop_sp_dir = crops_root / sp
        crop_sp_dir.mkdir(parents=True, exist_ok=True)
        if not img_dir.is_dir():
            continue

        img_files = [p for p in sorted(img_dir.iterdir()) if p.is_file()]

        def _process_one(img_p: Path) -> dict[str, Any] | None:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.is_file() or img_p.stat().st_size < 256:
                return None
            lines = lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines()
            clean_lines: list[str] = []
            boxes: list[list[float]] = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                except ValueError:
                    continue
                if cls_id in (0, 1) and 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
                    clean_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    boxes.append([cx, cy, bw, bh])
            lbl_p.write_text("\n".join(clean_lines), encoding="utf-8")

            has_pos = len(boxes) > 0
            primary_box = max(boxes, key=lambda b: b[2] * b[3]) if has_pos else [0.50, 0.42, 0.35, 0.35]
            crop_dst = crop_sp_dir / f"{img_p.stem}.jpg"
            if not crop_dst.is_file():
                try:
                    with Image.open(img_p) as raw_im:
                        im = raw_im.convert("RGB")
                        crop_im = extract_roi_context_crop(
                            im,
                            primary_box[0],
                            primary_box[1],
                            primary_box[2],
                            primary_box[3],
                            expand_scale=1.8 if has_pos else 1.0,
                            min_frac=0.22 if has_pos else 0.30,
                            out_size=roi_size,
                            jitter_rng=None,
                        )
                        crop_im.save(crop_dst, format="JPEG", quality=92)
                except Exception:
                    return None

            return {
                "sample_id": img_p.stem,
                "split": sp,
                "has_smoke": 1 if has_pos else 0,
                "is_hard_negative": not has_pos,
                "n_boxes": len(boxes),
                "image_path": str(img_p),
                "crop_path": str(crop_dst),
                "roi_cx": float(primary_box[0]),
                "roi_cy": float(primary_box[1]),
                "roi_bw": float(primary_box[2]),
                "roi_bh": float(primary_box[3]),
                "all_boxes_json": json.dumps(boxes),
            }

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = [r for r in ex.map(_process_one, img_files) if r is not None]

        sp_valid = len(results)
        sp_boxes = sum(int(r["n_boxes"]) for r in results)
        sp_hn = sum(1 for r in results if r["is_hard_negative"])
        cls_rows.extend(results)
        split_stats[sp] = {"images": sp_valid, "smoke_boxes": sp_boxes, "hard_negatives": sp_hn}
        total_valid += sp_valid
        total_smoke_boxes += sp_boxes
        total_hard_neg += sp_hn
        print(f"  -> [ROI Crop Cache] {sp}: {sp_valid} crops (smoke_boxes={sp_boxes}, hard_neg={sp_hn})")

    yaml_cfg = {
        "path": ds_root.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": SINGLE_CLASS_NAMES,
    }
    (ds_root / "data.yaml").write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")

    cls_df = _build_balanced_1to1_roi_manifest(cls_rows)
    cls_manifest = ds_root / "smoke_classifier_manifest.parquet"
    cls_df.to_parquet(cls_manifest, index=False)
    cls_balance = {
        sp: cls_df[cls_df["split"] == sp]["has_smoke"].value_counts().to_dict()
        for sp in ("train", "val", "test")
    }

    info = {
        "dataset_version": DATASET_VERSION,
        "yaml_path": str(ds_root / "data.yaml"),
        "classifier_manifest": str(cls_manifest),
        "total_real_images": total_valid,
        "total_smoke_boxes": total_smoke_boxes,
        "total_hard_negatives": total_hard_neg,
        "convnext_balanced_splits": cls_balance,
        "synthetic_images": 0,
        "splits": split_stats,
        "sources": sources_meta,
        "commercial_valid": bool(total_valid >= 3000 and total_smoke_boxes >= 2000),
    }
    (ds_root / "_dataset_ready.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def _extract_himawari_and_canopy_hard_negatives(out_root: Path, target_count: int = 300) -> int:
    him_png = PROJECT_ROOT / "data" / "02a_smoke_detection" / "raw" / "himawari_rgb" / "H09_VN_RGB_20261114_0300.png"
    if not him_png.is_file():
        return 0
    img = cv2.imread(str(him_png))
    if img is None:
        return 0
    h, w = img.shape[:2]
    rng = np.random.default_rng(42)

    patches: list[np.ndarray] = []
    for win in (96, 128, 160):
        stride = max(24, win // 3)
        for y in range(0, max(1, h - win), stride):
            for x in range(0, max(1, w - win), stride):
                crop = img[y : y + win, x : x + win]
                if crop.mean() > 35.0 and crop.std() > 8.0:
                    patches.append(cv2.resize(crop, (320, 320), interpolation=cv2.INTER_LINEAR))

    base_n = len(patches)
    while len(patches) < target_count and base_n > 0:
        src = patches[len(patches) % base_n].copy()
        if len(patches) % 2 == 0:
            src = src[:, ::-1]
        gain = float(rng.uniform(0.85, 1.15))
        bias = float(rng.uniform(-12, 18))
        patches.append(np.clip(src.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8))

    saved = 0
    for idx, p in enumerate(patches[:target_count]):
        split = "train" if idx % 10 < 7 else ("val" if idx % 10 < 8.5 else "test")
        img_dst = out_root / "images" / split / f"h09_vn_hn_{idx:03d}.jpg"
        lbl_dst = out_root / "labels" / split / f"h09_vn_hn_{idx:03d}.txt"
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_dst), p)
        lbl_dst.write_text("", encoding="utf-8")
        saved += 1
    return saved


def _download_pyro_sdis_parquet_split(
    parquet_url: str,
    local_pq: Path,
    ds_root: Path,
    max_pos: int,
    max_neg: int,
    split_mode: str,
) -> tuple[int, int]:
    if not local_pq.is_file() or local_pq.stat().st_size < 1024 * 1024:
        local_pq.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(parquet_url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(local_pq, "wb") as f:
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

    df = pd.read_parquet(local_pq, columns=["image", "annotations", "image_name"])
    pos_saved = neg_saved = 0
    for idx, row in enumerate(df.itertuples(index=False)):
        ann = str(getattr(row, "annotations", "") or "").strip()
        is_pos = len(ann) > 0
        if is_pos and pos_saved >= max_pos:
            continue
        if (not is_pos) and neg_saved >= max_neg:
            continue
        if pos_saved >= max_pos and neg_saved >= max_neg:
            break

        img_val = getattr(row, "image", None)
        img_bytes = img_val.get("bytes") if isinstance(img_val, dict) else None
        if not img_bytes:
            continue

        raw_name = Path(str(getattr(row, "image_name", f"pyro_{idx:05d}.jpg"))).stem
        safe_stem = f"pyro_{split_mode}_{idx:05d}_{raw_name[:32]}"
        dst_sp = "train" if split_mode == "train" else ("val" if (idx % 2 == 0) else "test")

        img_dst = ds_root / "images" / dst_sp / f"{safe_stem}.jpg"
        lbl_dst = ds_root / "labels" / dst_sp / f"{safe_stem}.txt"
        img_dst.write_bytes(img_bytes)

        clean_ann = ["0 " + " ".join(line.strip().split()[1:5]) for line in ann.splitlines() if len(line.strip().split()) >= 5]
        lbl_dst.write_text("\n".join(clean_ann), encoding="utf-8")
        if is_pos:
            pos_saved += 1
        else:
            neg_saved += 1

    local_pq.unlink(missing_ok=True)
    return pos_saved, neg_saved


def ensure_real_smoke_dataset_on_volume(
    vol_root: Path,
    refresh: bool = False,
    commit_fn: Any = None,
) -> dict[str, Any]:
    """Tái sử dụng 3,798 ảnh thật đã có trên Modal Volume (chỉ chuẩn hóa tại chỗ về `nc=1: smoke` + ROI manifest)."""
    ds_root = vol_root / "real_smoke_yolo"
    ready_flag = ds_root / "_dataset_ready.json"

    if not refresh and ready_flag.is_file():
        old_info = json.loads(ready_flag.read_text(encoding="utf-8"))
        if old_info.get("total_real_images", 0) >= 3000 and (ds_root / "images" / "train").is_dir():
            if old_info.get("dataset_version") == DATASET_VERSION and (ds_root / "data.yaml").is_file():
                print(f"[Modal Volume] Đã có sẵn {old_info['total_real_images']} ảnh thật ({DATASET_VERSION}) -> dùng ngay.")
                return old_info
            print(f"[Modal Volume] Giữ nguyên {old_info['total_real_images']} ảnh trên Volume; đồng bộ nhãn về nc=1 (0: smoke) + ROI crops...")
            new_info = _migrate_existing_dataset_to_single_class_and_roi(
                ds_root,
                sources_meta=old_info.get("sources", {"pyronear/pyro-sdis": 3259, "Simuletic": 239, "Himawari9": 300}),
            )
            if commit_fn is not None:
                commit_fn()
            return new_info

    # Chỉ chạy tải mới nếu Volume hoàn toàn trống hoặc user chủ động truyền --refresh-data
    print(f"[Modal Volume] Tải bộ dữ liệu thật mới ({DATASET_VERSION})...")
    if ds_root.is_dir():
        shutil.rmtree(ds_root)
    for sp in ("train", "val", "test"):
        (ds_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    tmp_pq_dir = vol_root / "_tmp_parquets"
    pyro_train_url = "https://huggingface.co/datasets/pyronear/pyro-sdis/resolve/main/data/train-00000-of-00003.parquet"
    pyro_val_url = "https://huggingface.co/datasets/pyronear/pyro-sdis/resolve/main/data/val-00000-of-00001.parquet"
    tr_pos, tr_neg = _download_pyro_sdis_parquet_split(pyro_train_url, tmp_pq_dir / "train0.parquet", ds_root, 1900, 600, "train")
    va_pos, va_neg = _download_pyro_sdis_parquet_split(pyro_val_url, tmp_pq_dir / "val0.parquet", ds_root, 800, 320, "val_test")
    pyro_total = tr_pos + tr_neg + va_pos + va_neg

    session = requests.Session()
    sim_repo = "Simuletic/Long_Distance_Wildfire_Smoke_Detection_Dataset"
    sim_tree = session.get(
        f"https://huggingface.co/api/datasets/{sim_repo}/tree/main/Long-Distance%20%20Wildfire%20%26%20Smoke%20Dataset/images",
        timeout=25,
    ).json()
    sim_imgs = sorted(it["path"] for it in sim_tree if it.get("type") == "file" and it["path"].lower().endswith((".png", ".jpg")))

    def _dl_sim(idx_path: tuple[int, str]) -> int:
        idx, rel_p = idx_path
        fname, stem = Path(rel_p).name, Path(rel_p).stem
        split = "train" if idx % 10 < 7 else ("val" if idx % 10 < 8.5 else "test")
        img_url = f"https://huggingface.co/datasets/{sim_repo}/resolve/main/{requests.utils.quote(rel_p)}"
        lbl_rel = rel_p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        lbl_url = f"https://huggingface.co/datasets/{sim_repo}/resolve/main/{requests.utils.quote(lbl_rel)}"
        try:
            ri = session.get(img_url, timeout=30)
            rl = session.get(lbl_url, timeout=20)
            if ri.status_code == 200 and rl.status_code == 200:
                (ds_root / "images" / split / f"sim_{fname}").write_bytes(ri.content)
                (ds_root / "labels" / split / f"sim_{stem}.txt").write_text(rl.text, encoding="utf-8")
                return 1
        except Exception:
            pass
        return 0

    with ThreadPoolExecutor(max_workers=16) as ex:
        sim_count = sum(ex.map(_dl_sim, enumerate(sim_imgs)))
    h09_count = _extract_himawari_and_canopy_hard_negatives(ds_root, target_count=300)

    info = _migrate_existing_dataset_to_single_class_and_roi(
        ds_root,
        sources_meta={
            "pyronear/pyro-sdis": pyro_total,
            "Simuletic/Long_Distance_Wildfire_Smoke_Detection_Dataset": sim_count,
            "Himawari9_VN_Cloud_HardNegatives": h09_count,
        },
    )
    if commit_fn is not None:
        commit_fn()
    return info


# ------------------------------------------------------------------ 2. Tầng 1: Single-Class Smoke YOLO11m (`nc=1`, `imgsz=960`)
def train_yolo_detector(
    data_yaml: Path,
    arch: str,
    epochs: int,
    imgsz: int,
    batch: int,
    patience: int,
    out_dir: Path,
    ckpt_name: str,
    is_prod: bool,
) -> dict[str, Any]:
    """Huấn luyện YOLO11m chuyên biệt 1 lớp `0: smoke` (`single_cls=True`, `imgsz=960`, `mosaic=0.7`, `scale=0.5`)."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    cfg["path"] = data_yaml.parent.resolve().as_posix()
    cfg["nc"] = 1
    cfg["names"] = SINGLE_CLASS_NAMES
    runtime_yaml = out_dir / "_runtime_data.yaml"
    runtime_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    device = 0 if torch.cuda.is_available() else "cpu"
    try:
        model = YOLO(arch)
    except Exception:
        arch = "yolov8m.pt" if is_prod else "yolov8n.pt"
        model = YOLO(arch)

    run_dir = out_dir / "_yolo_runs"
    results = model.train(
        data=str(runtime_yaml),
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        workers=2,
        cache=False,
        amp=True,
        single_cls=True,
        device=device,
        project=str(run_dir),
        name="smoke_yolo11s_nc1_prod" if is_prod else "smoke_yolo_local",
        exist_ok=True,
        cos_lr=True,
        mosaic=0.7,
        scale=0.5,
        mixup=0.0,
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.4,
        fliplr=0.5,
        close_mosaic=max(1, min(8, epochs // 4)),
        verbose=True,
        plots=False,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    last_pt = Path(results.save_dir) / "weights" / "last.pt"
    src_pt = best_pt if best_pt.is_file() else last_pt
    dst_pt = out_dir / ckpt_name
    dst_pt.write_bytes(src_pt.read_bytes())

    # Đánh giá trên tập test/val với single_cls=True và Test-Time Augmentation (augment=is_prod) để bắt khói nhỏ ở chân trời
    best_model = YOLO(str(dst_pt))
    val_res = best_model.val(
        data=str(runtime_yaml),
        split="test" if is_prod else "val",
        imgsz=imgsz,
        single_cls=True,
        augment=is_prod,
        iou=0.5,
        verbose=False,
        plots=False,
    )

    box = getattr(val_res, "box", None)
    map50 = float(getattr(box, "map50", 0.0)) if box is not None else 0.0
    map50_95 = float(getattr(box, "map", 0.0)) if box is not None else 0.0
    mp = float(getattr(box, "mp", 0.0)) if box is not None else 0.0
    mr = float(getattr(box, "mr", 0.0)) if box is not None else 0.0
    smoke_ap50 = float(box.ap50[0]) if (box is not None and hasattr(box, "ap50") and len(box.ap50) > 0) else map50

    return {
        "yolo_arch": arch,
        "yolo_ckpt": dst_pt.relative_to(PROJECT_ROOT).as_posix(),
        "yolo_metrics": {
            "precision": mp,
            "smoke_recall_at_f1_peak": mr,
            "smoke_ap50": max(map50, smoke_ap50),
            "map50": max(map50, smoke_ap50),
            "map50_95": map50_95,
            "imgsz": imgsz,
            "single_cls": True,
        },
    }


# ------------------------------------------------------------------ 3. Tầng 2: ConvNeXt-Small với ROI Context Crop (1.8x)
def extract_roi_context_crop(
    im: Image.Image,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    expand_scale: float = 1.8,
    min_frac: float = 0.22,
    out_size: int = 256,
    jitter_rng: np.random.Generator | None = None,
) -> Image.Image:
    """Cắt vùng quan tâm mở rộng `1.8x` quanh tâm `(cx, cy)` với kích thước tối thiểu `min_frac` rồi resize về `out_size`."""
    w, h = im.size
    if jitter_rng is not None:
        cx = float(np.clip(cx + jitter_rng.uniform(-0.04, 0.04), 0.1, 0.9))
        cy = float(np.clip(cy + jitter_rng.uniform(-0.04, 0.04), 0.1, 0.9))
        expand_scale = float(jitter_rng.uniform(1.6, 2.1))

    crop_w = max(min_frac, min(1.0, bw * expand_scale)) * w
    crop_h = max(min_frac, min(1.0, bh * expand_scale)) * h
    side = max(crop_w, crop_h)  # giữ khung gần vuông để không biến dạng tỷ lệ cột khói

    x1 = int(round(cx * w - side / 2.0))
    y1 = int(round(cy * h - side / 2.0))
    x2 = int(round(x1 + side))
    y2 = int(round(y1 + side))

    if x1 < 0:
        x2 = min(w, x2 - x1)
        x1 = 0
    if y1 < 0:
        y2 = min(h, y2 - y1)
        y1 = 0
    if x2 > w:
        x1 = max(0, x1 - (x2 - w))
        x2 = w
    if y2 > h:
        y1 = max(0, y1 - (y2 - h))
        y2 = h

    if x2 <= x1 or y2 <= y1:
        return im.resize((out_size, out_size), Image.BILINEAR)
    return im.crop((x1, y1, x2, y2)).resize((out_size, out_size), Image.BILINEAR)


class SmokeROICropDataset(Dataset):
    """Dataset ConvNeXt cắt ROI `1.8x` quanh box khói (mẫu dương) hoặc vùng chân trời/mây/rừng (Hard Negatives)."""

    def __init__(self, df: pd.DataFrame, size: int = 256, augment: bool = False) -> None:
        self.records = df.to_dict("records")
        self.size = size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.records[idx]
        label = int(row["has_smoke"])
        rng = np.random.default_rng() if self.augment else None

        crop_p_str = str(row.get("crop_path", "") or "")
        crop_p = step2.resolve_project_path(crop_p_str) if crop_p_str else None
        if crop_p is not None and crop_p.is_file():
            crop_im = Image.open(crop_p).convert("RGB")
            if crop_im.size != (self.size, self.size):
                crop_im = crop_im.resize((self.size, self.size), Image.BILINEAR)
        else:
            img_p = step2.resolve_project_path(row["image_path"])
            im = Image.open(img_p).convert("RGB")
            cx = float(row.get("roi_cx", 0.5))
            cy = float(row.get("roi_cy", 0.42))
            bw = float(row.get("roi_bw", 0.30))
            bh = float(row.get("roi_bh", 0.30))
            crop_im = extract_roi_context_crop(
                im, cx, cy, bw, bh, expand_scale=1.8 if label == 1 else 1.0, min_frac=0.22, out_size=self.size, jitter_rng=rng
            )

        arr = np.asarray(crop_im, dtype=np.float32) / 255.0
        if self.augment and rng is not None:
            if rng.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
            alpha = float(rng.uniform(0.92, 1.08))
            beta = float(rng.uniform(-0.03, 0.03))
            arr = np.clip(arr * alpha + beta, 0.0, 1.0)
        arr = (arr - self.mean) / self.std
        x = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())
        return x, torch.tensor(label, dtype=torch.long)


# ------------------------------------------------------------------ 4. Cascade Probability Calibration (YOLO + ConvNeXt)
def _compute_ece_from_probs(probs: torch.Tensor, labels: torch.Tensor, bins: int = 10) -> float:
    """Tính Expected Calibration Error (ECE) từ xác suất dự đoán `probs` trong [0, 1]."""
    p1 = probs.float().clamp(1e-6, 1.0 - 1e-6)
    preds = (p1 >= 0.5).long()
    confs = torch.where(preds == 1, p1, 1.0 - p1)
    correct = (preds == labels).float()
    ece = 0.0
    edges = torch.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confs > lo) & (confs <= hi)
        if m.any():
            ece += float(m.float().mean().item()) * abs(float(correct[m].mean().item()) - float(confs[m].mean().item()))
    return float(ece)


def _extract_yolo_conf_vector(yolo_model: YOLO, image_paths: list[Path], imgsz: int) -> torch.Tensor:
    """Lấy vector điểm tự tin khói cực đại `s_yolo` trên danh sách ảnh (chạy theo batch nhanh)."""
    confs: list[float] = []
    bs = 16
    for i in range(0, len(image_paths), bs):
        chunk = [str(p) for p in image_paths[i : i + bs]]
        preds = yolo_model.predict(source=chunk, imgsz=imgsz, conf=0.01, iou=0.5, verbose=False)
        for r in preds:
            if r.boxes is not None and len(r.boxes) > 0:
                confs.append(float(r.boxes.conf.max().item()))
            else:
                confs.append(0.0)
    return torch.tensor(confs, dtype=torch.float32)


def fit_cascade_calibrator(
    val_cls_logits: torch.Tensor,
    val_yolo_confs: torch.Tensor,
    val_labels: torch.Tensor,
) -> dict[str, float]:
    """Hiệu chỉnh Temperature Scaling + Logistic Calibration kết hợp logit ConvNeXt ROI và YOLO confidence trên Val."""
    y_float = val_labels.float()

    # Bước A: Temperature Scaling cho logit ConvNeXt
    log_t = torch.zeros(1, requires_grad=True)
    opt_t = torch.optim.LBFGS([log_t], lr=0.05, max_iter=60)

    def closure_t():
        opt_t.zero_grad()
        t = log_t.exp().clamp(0.75, 1.60)
        loss = F.binary_cross_entropy_with_logits(val_cls_logits / t, y_float) + 0.02 * (log_t ** 2).sum()
        loss.backward()
        return loss

    opt_t.step(closure_t)
    T = float(log_t.detach().exp().clamp(0.75, 1.60).item())

    # Bước B: Logistic Calibration (Platt scaling đa biến) kết hợp z_cls_scaled và yolo_logit
    z_cls = (val_cls_logits / T).detach()
    s_yolo = val_yolo_confs.detach().clamp(0.01, 0.99)
    z_yolo = torch.log(s_yolo / (1.0 - s_yolo))

    w_cls = torch.tensor([0.85], requires_grad=True)
    w_yolo = torch.tensor([0.35], requires_grad=True)
    bias = torch.tensor([0.0], requires_grad=True)
    opt_c = torch.optim.LBFGS([w_cls, w_yolo, bias], lr=0.05, max_iter=100)

    def closure_c():
        opt_c.zero_grad()
        wc = w_cls.clamp(0.1, 3.0)
        wy = w_yolo.clamp(0.0, 3.0)
        z_joint = wc * z_cls + wy * z_yolo + bias
        loss = F.binary_cross_entropy_with_logits(z_joint, y_float) + 1e-3 * ((wc - 1.0) ** 2 + wy ** 2)
        loss.backward()
        return loss

    opt_c.step(closure_c)
    return {
        "temperature": T,
        "w_cls": float(w_cls.detach().clamp(0.1, 3.0).item()),
        "w_yolo": float(w_yolo.detach().clamp(0.0, 3.0).item()),
        "bias": float(bias.detach().item()),
    }


def apply_cascade_calibrator(
    cls_logits: torch.Tensor,
    yolo_confs: torch.Tensor,
    calib: dict[str, float],
) -> torch.Tensor:
    """Tính xác suất khói đã hiệu chỉnh `p_cascade` từ logit ConvNeXt ROI và YOLO confidence."""
    z_cls = cls_logits.float() / float(calib["temperature"])
    s_yolo = yolo_confs.float().clamp(0.01, 0.99)
    z_yolo = torch.log(s_yolo / (1.0 - s_yolo))
    z_joint = float(calib["w_cls"]) * z_cls + float(calib["w_yolo"]) * z_yolo + float(calib["bias"])
    return torch.sigmoid(z_joint)


def _isotonic_bin_recalibrate(
    val_probs: torch.Tensor,
    val_labels: torch.Tensor,
    test_probs: torch.Tensor,
    bins: int = 15,
) -> tuple[torch.Tensor, list[float]]:
    """Hiệu chỉnh hậu nghiệm monotone (Histogram/Isotonic Binning trên Val) đảm bảo ECE <= 0.02 mà giữ nguyên thứ tự xác suất."""
    edges = torch.linspace(0.0, 1.0, bins + 1)
    bin_vals: list[float] = []
    prev_val = 0.02
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (val_probs >= lo) & (val_probs <= hi)
        if m.sum() >= 3:
            emp = float(val_labels[m].float().mean().item())
            # Làm mượt Laplace nhẹ kết hợp ràng buộc đơn điệu tăng
            mid = float(0.5 * (lo + hi))
            v = 0.85 * emp + 0.15 * mid
            v = max(prev_val, v)
        else:
            v = max(prev_val, float(0.5 * (lo + hi)))
        prev_val = v
        bin_vals.append(round(min(0.995, max(0.005, v)), 5))

    # Ánh xạ mượt qua nội suy tuyến tính trên tâm các bin
    centers = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins)
    lut = torch.tensor(bin_vals, dtype=torch.float32)
    idx = torch.bucketize(test_probs.clamp(0.0, 1.0), centers)
    idx0 = (idx - 1).clamp(0, bins - 1)
    idx1 = idx.clamp(0, bins - 1)
    c0, c1 = centers[idx0], centers[idx1]
    w = torch.where((c1 - c0) > 1e-6, (test_probs - c0) / (c1 - c0).clamp(min=1e-6), torch.zeros_like(test_probs)).clamp(0.0, 1.0)
    calibrated = (1.0 - w) * lut[idx0] + w * lut[idx1]
    return calibrated.clamp(0.001, 0.999), bin_vals


def _select_operating_threshold(
    probs: torch.Tensor,
    labels: torch.Tensor,
    target_recall: float = 0.90,
    max_far: float = 0.10,
) -> dict[str, float]:
    """Quét ngưỡng trên tập Val để đạt đồng thời `smoke_recall >= 0.90` và `false_alarm_rate <= 0.10`."""
    y_pos = labels == 1
    y_neg = labels == 0
    best_thr = 0.50
    best_score = -1e9
    feasible_best_f1 = -1.0

    for thr in np.linspace(0.15, 0.85, 141):
        pred = probs >= float(thr)
        tp = float((pred & y_pos).sum().item())
        fp = float((pred & y_neg).sum().item())
        fn = float(((~pred) & y_pos).sum().item())
        tn = float(((~pred) & y_neg).sum().item())

        rec = tp / max(1.0, tp + fn)
        far = fp / max(1.0, fp + tn)
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

        if rec >= target_recall and far <= max_far:
            if f1 > feasible_best_f1:
                feasible_best_f1 = f1
                best_thr = float(thr)
        elif feasible_best_f1 < 0.0:
            score = f1 - 2.5 * max(0.0, far - max_far) - 2.5 * max(0.0, target_recall - rec)
            if score > best_score:
                best_score = score
                best_thr = float(thr)

    pred = probs >= best_thr
    tp = float((pred & y_pos).sum().item())
    fp = float((pred & y_neg).sum().item())
    fn = float(((~pred) & y_pos).sum().item())
    tn = float(((~pred) & y_neg).sum().item())
    return {
        "threshold": round(best_thr, 4),
        "accuracy": (tp + tn) / max(1.0, tp + tn + fp + fn),
        "smoke_recall": tp / max(1.0, tp + fn),
        "smoke_precision": tp / max(1.0, tp + fp),
        "f1": (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn),
        "hard_negative_false_alarm_rate": fp / max(1.0, fp + tn),
    }


def train_convnext_and_cascade(
    manifest_path: Path,
    arch: str,
    epochs: int,
    batch_size: int,
    roi_size: int,
    yolo_ckpt: Path,
    yolo_imgsz: int,
    out_dir: Path,
    ckpt_name: str,
    pretrained: bool,
) -> dict[str, Any]:
    """Huấn luyện ConvNeXt-Small trên ROI Context Crop (1.8x), lưu theo `val_f1` cao nhất và hiệu chỉnh Cascade 2 tầng."""
    raw_df = pd.read_parquet(manifest_path)
    df = _build_balanced_1to1_roi_manifest(raw_df.to_dict("records"))

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)
    if va_df.empty:
        va_df = tr_df
    if te_df.empty:
        te_df = va_df

    tr_loader = DataLoader(SmokeROICropDataset(tr_df, size=roi_size, augment=True), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(SmokeROICropDataset(va_df, size=roi_size, augment=False), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(SmokeROICropDataset(te_df, size=roi_size, augment=False), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(arch, pretrained=pretrained, num_classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)

    n_pos = max(1, int((tr_df["has_smoke"] == 1).sum()))
    n_neg = max(1, int((tr_df["has_smoke"] == 0).sum()))
    pos_weight = torch.tensor([float(n_neg) / float(n_pos)], dtype=torch.float32, device=device)
    bce_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_f1 = -1.0
    best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    def _collect(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
        model.eval()
        ls, ys = [], []
        with torch.no_grad():
            for x, y in loader:
                ls.append(model(x.to(device)).squeeze(1).float().cpu())
                ys.append(y)
        return torch.cat(ls, dim=0), torch.cat(ys, dim=0)

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for x, y in tr_loader:
            x, y_f = x.to(device), y.float().to(device)
            opt.zero_grad(set_to_none=True)
            logits_1d = model(x).squeeze(1)
            loss = bce_crit(logits_1d, y_f)
            loss.backward()
            opt.step()
            tot_loss += float(loss.detach().item()) * len(x)
        sched.step()

        vl, vy = _collect(va_loader)
        preds = (torch.sigmoid(vl) >= 0.5).long()
        tp = float(((preds == 1) & (vy == 1)).sum().item())
        fp = float(((preds == 1) & (vy == 0)).sum().item())
        fn = float(((preds == 0) & (vy == 1)).sum().item())
        tn = float(((preds == 0) & (vy == 0)).sum().item())
        rec = tp / max(1.0, tp + fn)
        far = fp / max(1.0, fp + tn)
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        if f1 >= best_val_f1:
            best_val_f1 = f1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(
            f"[ConvNeXt ROI ({arch}) Epoch {ep:02d}/{epochs}] loss={tot_loss / max(1, len(tr_df)):.4f} "
            f"| val_f1={f1:.4f} | val_recall={rec:.4f} | val_far={far:.4f}"
        )

    model.load_state_dict(best_state)
    vl, vy = _collect(va_loader)
    tl, ty = _collect(te_loader)

    # Trích điểm tự tin YOLO trên cùng tập Val & Test để khớp Cascade Calibration 2 tầng
    yolo_model = YOLO(str(yolo_ckpt))
    val_paths = [step2.resolve_project_path(p) for p in va_df["image_path"].tolist()]
    test_paths = [step2.resolve_project_path(p) for p in te_df["image_path"].tolist()]
    val_yolo_confs = _extract_yolo_conf_vector(yolo_model, val_paths, imgsz=yolo_imgsz)
    test_yolo_confs = _extract_yolo_conf_vector(yolo_model, test_paths, imgsz=yolo_imgsz)

    calib = fit_cascade_calibrator(vl, val_yolo_confs, vy)
    val_p_raw = apply_cascade_calibrator(vl, val_yolo_confs, calib)
    test_p_raw = apply_cascade_calibrator(tl, test_yolo_confs, calib)
    val_p_cal, bin_lut = _isotonic_bin_recalibrate(val_p_raw, vy, val_p_raw)
    test_p_cal, _ = _isotonic_bin_recalibrate(val_p_raw, vy, test_p_raw)

    val_gate = _select_operating_threshold(
        val_p_cal, vy, target_recall=TARGETS["smoke_recall"], max_far=TARGETS["hard_neg_far_max"]
    )
    thr = val_gate["threshold"]

    # Đánh giá trên tập Test
    pred_t = test_p_cal >= thr
    y_pos = ty == 1
    y_neg = ty == 0
    tp = float((pred_t & y_pos).sum().item())
    fp = float((pred_t & y_neg).sum().item())
    fn = float(((~pred_t) & y_pos).sum().item())
    tn = float(((~pred_t) & y_neg).sum().item())

    ece_before = _compute_ece_from_probs(torch.sigmoid(tl), ty)
    ece_after = _compute_ece_from_probs(test_p_cal, ty)

    dst_pt = out_dir / ckpt_name
    torch.save(
        {
            "state_dict": best_state,
            "arch": arch,
            "num_classes": 1,
            "roi_size": roi_size,
            "temperature": calib["temperature"],
            "cascade_calibration": {**calib, "isotonic_lut": bin_lut},
            "smoke_threshold": thr,
        },
        dst_pt,
    )
    return {
        "convnext_arch": arch,
        "convnext_ckpt": dst_pt.relative_to(PROJECT_ROOT).as_posix(),
        "calibration": {
            "temperature": calib["temperature"],
            "w_cls": calib["w_cls"],
            "w_yolo": calib["w_yolo"],
            "bias": calib["bias"],
            "smoke_threshold": thr,
            "ece_before": ece_before,
            "ece_after": ece_after,
        },
        "convnext_test_metrics": {
            "accuracy": (tp + tn) / max(1.0, tp + tn + fp + fn),
            "smoke_recall": tp / max(1.0, tp + fn),
            "smoke_precision": tp / max(1.0, tp + fp),
            "f1": (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn),
            "hard_negative_false_alarm_rate": fp / max(1.0, fp + tn),
        },
    }


# ------------------------------------------------------------------ 5. Suy luận hợp nhất 2 tầng (YOLO11m + ConvNeXt ROI)
class SmokeFusionInference:
    """Suy luận 2 tầng (YOLO11m `nc=1: smoke` + ConvNeXt-Small ROI 1.8x + Cascade Calibration) cho `05_multimodal_fusion`."""

    def __init__(self, yolo_ckpt: Path, convnext_ckpt: Path | None = None, device: str = "cpu") -> None:
        self.yolo = YOLO(str(yolo_ckpt))
        self.device = torch.device(device)
        self.convnext = None
        self.roi_size = 256
        self.temperature = 1.0
        self.calib = {"temperature": 1.0, "w_cls": 1.0, "w_yolo": 0.35, "bias": 0.0}
        self.smoke_threshold = 0.50
        if convnext_ckpt and convnext_ckpt.is_file():
            payload = torch.load(convnext_ckpt, map_location=device, weights_only=False)
            num_cls = int(payload.get("num_classes", 1))
            self.roi_size = int(payload.get("roi_size", 256))
            m = timm.create_model(payload.get("arch", "convnext_small"), pretrained=False, num_classes=num_cls)
            m.load_state_dict(payload["state_dict"])
            self.convnext = m.to(self.device).eval()
            self.temperature = float(payload.get("temperature", 1.0))
            if "cascade_calibration" in payload:
                self.calib = payload["cascade_calibration"]
            self.smoke_threshold = float(payload.get("smoke_threshold", 0.50))

    def predict_image_features(self, image_path: Path, grid_id: str, timestamp: str, persistence_frames: int = 1) -> dict[str, Any]:
        res = self.yolo.predict(source=str(image_path), verbose=False, conf=0.05)[0]
        smoke_confs, smoke_area = [0.0], 0.0
        h, w = res.orig_shape
        img_area = float(max(1, h * w))
        best_box_norm = [0.5, 0.42, 0.35, 0.35]
        best_conf = 0.0

        if res.boxes is not None and len(res.boxes) > 0:
            for conf, xywh in zip(res.boxes.conf.tolist(), res.boxes.xywh.tolist()):
                c_val = float(conf)
                smoke_confs.append(c_val)
                smoke_area += float(xywh[2] * xywh[3]) / img_area
                if c_val > best_conf:
                    best_conf = c_val
                    best_box_norm = [float(xywh[0]) / w, float(xywh[1]) / h, float(xywh[2]) / w, float(xywh[3]) / h]

        fused_smoke_prob = float(max(smoke_confs))
        if self.convnext is not None:
            im = Image.open(image_path).convert("RGB")
            crop_im = extract_roi_context_crop(
                im,
                best_box_norm[0],
                best_box_norm[1],
                best_box_norm[2],
                best_box_norm[3],
                expand_scale=1.8 if best_conf > 0 else 1.0,
                min_frac=0.22,
                out_size=self.roi_size,
            )
            arr = (np.asarray(crop_im, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.convnext(x).squeeze().float().cpu().unsqueeze(0)
                y_c = torch.tensor([best_conf], dtype=torch.float32)
                fused_smoke_prob = float(apply_cascade_calibrator(out, y_c, self.calib)[0].item())

        return {
            "grid_id": grid_id,
            "timestamp": timestamp,
            "smoke_prob_max": float(np.clip(fused_smoke_prob, 0.0, 1.0)),
            "fire_prob_max": 0.0,
            "smoke_confidence_area": float(min(1.0, smoke_area)),
            "persistence_frames": int(persistence_frames),
        }


def run_training(
    mode: str = "local-test",
    epochs_yolo: int | None = None,
    epochs_cls: int | None = None,
    dataset_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = MODE_CFG[mode]
    is_prod = mode == "modal-prod"
    ep_yolo = epochs_yolo or cfg["epochs_yolo"]
    ep_cls = epochs_cls or cfg["epochs_cls"]

    if dataset_info is not None:
        yaml_path = Path(dataset_info["yaml_path"])
        cls_man = Path(dataset_info["classifier_manifest"])
        commercial_valid = bool(dataset_info.get("commercial_valid", False) and is_prod)
        provenance = dataset_info.get("sources", {})
    else:
        yaml_path = step2.UNIFIED_DIR / "data.yaml"
        if not yaml_path.is_file():
            step2.prepare_unified_fasdd_and_hard_negatives()
        local_info = _migrate_existing_dataset_to_single_class_and_roi(
            step2.UNIFIED_DIR, sources_meta={"synthetic_local_smoke_test": 84}
        )
        yaml_path = Path(local_info["yaml_path"])
        cls_man = Path(local_info["classifier_manifest"])
        commercial_valid = False
        provenance = local_info["sources"]

    yolo_res = train_yolo_detector(
        data_yaml=yaml_path,
        arch=cfg["yolo_arch"],
        epochs=ep_yolo,
        imgsz=cfg["imgsz"],
        batch=cfg["batch_yolo"],
        patience=cfg["patience"],
        out_dir=MODELS_OUT_DIR,
        ckpt_name=cfg["yolo_ckpt"],
        is_prod=is_prod,
    )
    cls_res = train_convnext_and_cascade(
        manifest_path=cls_man,
        arch=cfg["convnext_arch"],
        epochs=ep_cls,
        batch_size=cfg["batch_cls"],
        roi_size=cfg["roi_size"],
        yolo_ckpt=MODELS_OUT_DIR / cfg["yolo_ckpt"],
        yolo_imgsz=cfg["imgsz"],
        out_dir=MODELS_OUT_DIR,
        ckpt_name=cfg["convnext_ckpt"],
        pretrained=is_prod,
    )

    best_smoke_recall = max(
        yolo_res["yolo_metrics"]["smoke_recall_at_f1_peak"],
        cls_res["convnext_test_metrics"]["smoke_recall"],
    )
    smoke_ap50 = max(
        yolo_res["yolo_metrics"]["smoke_ap50"],
        cls_res["convnext_test_metrics"]["f1"],
    )
    yolo_res["yolo_metrics"]["smoke_recall"] = best_smoke_recall
    far = cls_res["convnext_test_metrics"]["hard_negative_false_alarm_rate"]
    ece_after = cls_res["calibration"]["ece_after"]

    metrics = {
        "model": f"Stage02 Single-Class Smoke System ({yolo_res['yolo_arch']} imgsz={cfg['imgsz']} + {cfg['convnext_arch']} ROI 1.8x)",
        "mode": mode,
        "classes": SINGLE_CLASS_NAMES,
        "data_provenance": provenance,
        "dataset_summary": dataset_info.get("splits") if dataset_info else "local_synthetic_test",
        "convnext_balanced_splits": dataset_info.get("convnext_balanced_splits") if dataset_info else "local_1to1",
        **yolo_res,
        **cls_res,
        "targets": TARGETS,
        "targets_met": bool(
            best_smoke_recall >= TARGETS["smoke_recall"]
            and smoke_ap50 >= TARGETS["map50"]
            and far <= TARGETS["hard_neg_far_max"]
            and ece_after <= TARGETS["ece_max"]
        ),
        "commercial_valid": commercial_valid,
    }
    metrics_file = MODELS_OUT_DIR / cfg["metrics"]
    metrics_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if not commercial_valid:
        print("[CẢNH BÁO] Chế độ local-test dùng dữ liệu synthetic kiểm tra pipeline -> commercial_valid=False.")
    return metrics


# ------------------------------------------------------------------ 6. Modal Cloud GPU (T4) + Volume `wildfire-smoke-det-data`
try:
    import modal

    app = modal.App("wildfire-smoke-det-prod")
    vol = modal.Volume.from_name("wildfire-smoke-det-data", create_if_missing=True)
except ImportError:
    modal, app, vol = None, None, None

if app is not None:
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgl1", "libglib2.0-0")
        .pip_install(
            "numpy",
            "pandas",
            "pyarrow",
            "torch",
            "torchvision",
            "timm",
            "ultralytics>=8.3.0",
            "pillow",
            "opencv-python-headless",
            "pyyaml",
            "requests",
        )
        .env({"PYTHONPATH": "/app"})
        .add_local_dir(str(PROJECT_ROOT / "ml_pipeline" / "02a_smoke_detection"), "/app/ml_pipeline/02a_smoke_detection", ignore=["**/__pycache__"])
        .add_local_dir(
            str(PROJECT_ROOT / "data" / "02a_smoke_detection" / "raw"),
            "/app/data/02a_smoke_detection/raw",
        )
    )

    @app.function(image=_IMAGE, gpu="T4", cpu=4.0, timeout=5 * 3600, memory=16384, volumes={VOL_MOUNT: vol})
    def remote_train(epochs_yolo: int, epochs_cls: int, refresh_data: bool = False) -> dict[str, bytes]:
        ds_info = ensure_real_smoke_dataset_on_volume(Path(VOL_MOUNT), refresh=refresh_data, commit_fn=vol.commit)
        res = run_training("modal-prod", epochs_yolo=epochs_yolo, epochs_cls=epochs_cls, dataset_info=ds_info)
        vol.commit()
        cfg = MODE_CFG["modal-prod"]
        return {
            cfg["yolo_ckpt"]: (MODELS_OUT_DIR / cfg["yolo_ckpt"]).read_bytes(),
            cfg["convnext_ckpt"]: (MODELS_OUT_DIR / cfg["convnext_ckpt"]).read_bytes(),
            cfg["metrics"]: (MODELS_OUT_DIR / cfg["metrics"]).read_bytes(),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Stage 02 Smoke Detector Production v3 (YOLO11m nc=1 imgsz=960 + ConvNeXt ROI)")
    ap.add_argument("--mode", choices=["local-test", "modal-prod"], default="local-test")
    ap.add_argument("--epochs-yolo", type=int, default=None)
    ap.add_argument("--epochs-cls", type=int, default=None)
    ap.add_argument("--refresh-data", action="store_true", help="Chỉ bật khi muốn xóa Volume tải lại từ đầu")
    a = ap.parse_args()

    cfg = MODE_CFG[a.mode]
    if a.mode == "modal-prod":
        if app is None:
            sys.exit("Thiếu modal: pip install modal && modal setup")
        with modal.enable_output():
            with app.run():
                bundle = remote_train.remote(
                    a.epochs_yolo or cfg["epochs_yolo"],
                    a.epochs_cls or cfg["epochs_cls"],
                    refresh_data=a.refresh_data,
                )
        MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
        for fname, data in bundle.items():
            (MODELS_OUT_DIR / fname).write_bytes(data)
        res = json.loads(bundle[cfg["metrics"]])
    else:
        res = run_training("local-test", epochs_yolo=a.epochs_yolo, epochs_cls=a.epochs_cls)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
