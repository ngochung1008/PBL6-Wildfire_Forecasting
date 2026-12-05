"""Bước 1 (Giai đoạn 02): Khám phá & Kiểm tra toàn vẹn dữ liệu Smoke Detection.

Kiểm tra thực tế:
- `raw/fasdd/`: `data.yaml`, số lượng ảnh/nhãn khớp tên theo split, ảnh lỗi, phân bố kích thước bounding box (nhỏ/vừa/lớn).
- `raw/figlib/`: `figlib_manifest.parquet` (chuỗi, `has_smoke`, `offset_sec`, file tồn tại).
- `raw/himawari_rgb/`: `.npz` (`rgb`, `grid_lats`, `grid_lons`) và `.png`.
- `processed/` & `configs/model_registry.yaml` (`smoke_det`).

Chạy trên Windows PowerShell:
    python ml_pipeline/02a_smoke_detection/01_explore_and_validate_smoke_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_STAGE_DIR = PROJECT_ROOT / "data" / "02a_smoke_detection"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _box_size_bucket(area: float) -> str:
    if area < 0.01:
        return "small"
    if area < 0.10:
        return "medium"
    return "large"


def audit_fasdd(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Kiểm tra `raw/fasdd/`: `data.yaml`, khớp tên ảnh-nhãn `.txt`, ảnh lỗi và phân bố bounding box."""
    fasdd_dir = raw_dir / "fasdd"
    if not fasdd_dir.is_dir():
        return {"exists": False, "path": str(fasdd_dir)}

    yaml_path = fasdd_dir / "data.yaml"
    yaml_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) if yaml_path.is_file() else {}

    splits: dict[str, Any] = {}
    bbox_sizes = {"small": 0, "medium": 0, "large": 0}
    class_counts: dict[str, int] = {}
    corrupt_images = 0

    for split in ("train", "val", "test"):
        img_dir = fasdd_dir / "images" / split
        lbl_dir = fasdd_dir / "labels" / split
        imgs = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS] if img_dir.is_dir() else []
        lbls = [p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"] if lbl_dir.is_dir() else []

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        for p in imgs[:200]:
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                corrupt_images += 1

        for lp in lbls:
            for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = parts[0]
                    class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
                    w, h = float(parts[3]), float(parts[4])
                    bbox_sizes[_box_size_bucket(w * h)] += 1

        splits[split] = {
            "images": len(imgs),
            "labels": len(lbls),
            "matched_pairs": len(img_stems & lbl_stems),
            "images_without_label": len(img_stems - lbl_stems),
            "labels_without_image": len(lbl_stems - img_stems),
        }

    return {
        "exists": True,
        "path": str(fasdd_dir),
        "yaml_path_field": yaml_cfg.get("path", ""),
        "yaml_names": yaml_cfg.get("names", {}),
        "splits": splits,
        "corrupt_images_checked": corrupt_images,
        "class_counts": class_counts,
        "bbox_size_distribution": bbox_sizes,
    }


def audit_figlib(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Kiểm tra `raw/figlib/figlib_manifest.parquet`."""
    fig_dir = raw_dir / "figlib"
    man_path = fig_dir / "figlib_manifest.parquet"
    if not man_path.is_file():
        return {"exists": False, "path": str(man_path)}

    df = pd.read_parquet(man_path)
    local_found = 0
    if "local_path" in df.columns:
        for p in df["local_path"].astype(str):
            if p and (Path(p).is_file() or (PROJECT_ROOT / p).is_file()):
                local_found += 1

    return {
        "exists": True,
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "num_sequences": int(df["sequence_id"].nunique()) if "sequence_id" in df else 0,
        "has_smoke_counts": df["has_smoke"].value_counts().to_dict() if "has_smoke" in df else {},
        "split_counts": df["split"].value_counts().to_dict() if "split" in df else {},
        "status_counts": df["status"].value_counts().to_dict() if "status" in df else {},
        "local_files_found": local_found,
    }


def audit_himawari_rgb(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Kiểm tra `raw/himawari_rgb/` (.npz & .png)."""
    him_dir = raw_dir / "himawari_rgb"
    if not him_dir.is_dir():
        return {"exists": False, "path": str(him_dir)}

    npz_files = sorted(him_dir.glob("*.npz"))
    png_files = sorted(him_dir.glob("*.png"))
    samples: list[dict[str, Any]] = []
    for p in npz_files:
        with np.load(p, allow_pickle=True) as z:
            rgb = z["rgb"] if "rgb" in z else None
            samples.append(
                {
                    "file": p.name,
                    "keys": list(z.keys()),
                    "rgb_shape": list(rgb.shape) if rgb is not None else None,
                    "rgb_nan": int(np.isnan(rgb).sum()) if rgb is not None else None,
                    "lat_range": [float(z["grid_lats"].min()), float(z["grid_lats"].max())] if "grid_lats" in z else None,
                    "lon_range": [float(z["grid_lons"].min()), float(z["grid_lons"].max())] if "grid_lons" in z else None,
                }
            )
    return {
        "exists": True,
        "npz_count": len(npz_files),
        "png_count": len(png_files),
        "samples": samples,
    }


def run_full_audit(save_report: bool = True) -> dict[str, Any]:
    """Chạy kiểm toán toàn vẹn dữ liệu Giai đoạn 02."""
    reg = yaml.safe_load((PROJECT_ROOT / "configs" / "model_registry.yaml").read_text(encoding="utf-8"))
    proc_files = sorted(p.name for p in PROCESSED_DIR.iterdir()) if PROCESSED_DIR.is_dir() else []
    report = {
        "raw": {
            "fasdd": audit_fasdd(),
            "figlib": audit_figlib(),
            "himawari_rgb": audit_himawari_rgb(),
        },
        "processed_files": proc_files,
        "model_registry_smoke_det": reg.get("models", {}).get("smoke_det", {}),
    }
    if save_report:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORTS_DIR / "02a_smoke_detection_data_audit.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def print_audit_summary(report: dict[str, Any]) -> None:
    print("=" * 72)
    print("KIỂM TRA TOÀN VẸN DỮ LIỆU GIAI ĐOẠN 02 (02a_smoke_detection)")
    print("=" * 72)
    fa = report["raw"]["fasdd"]
    print(f"[FASDD] path_cfg='{fa.get('yaml_path_field')}' | names={fa.get('yaml_names')} | splits={fa.get('splits')}")
    print(f"        bbox_sizes={fa.get('bbox_size_distribution')} | corrupt={fa.get('corrupt_images_checked')}")
    fg = report["raw"]["figlib"]
    print(f"[FIGLIB] rows={fg.get('rows')} | seqs={fg.get('num_sequences')} | has_smoke={fg.get('has_smoke_counts')} | local={fg.get('local_files_found')}")
    hm = report["raw"]["himawari_rgb"]
    print(f"[HIMAWARI] npz={hm.get('npz_count')} | png={hm.get('png_count')} | samples={hm.get('samples')}")
    print(f"[PROCESSED] files={report.get('processed_files')}")
    print(f"[OUT] Đã lưu báo cáo: {REPORTS_DIR / '02a_smoke_detection_data_audit.json'}")


if __name__ == "__main__":
    rep = run_full_audit(save_report=True)
    print_audit_summary(rep)
