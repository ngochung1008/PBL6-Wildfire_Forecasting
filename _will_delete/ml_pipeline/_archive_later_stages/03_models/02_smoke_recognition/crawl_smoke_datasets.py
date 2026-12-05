"""Crawler & Trình chuẩn hóa Dữ liệu Phát hiện Khói (Model 2 — Smoke Plume Detection).

Hợp nhất 3 nguồn dữ liệu chuẩn cho bài toán nhận diện luồng khói (YOLOv8/RT-DETR & ViT/ConvNeXt):
1. **HPWREN FIgLib** (camera giám sát cháy rừng theo chuỗi thời gian thực, công khai tại CDN UCSD):
   chuỗi ảnh trước cháy (`has_smoke=0`) & sau bùng cháy (`has_smoke=1`), tách train/val/test theo từng sự kiện.
2. **FASDD (Fire & Smoke Detection Dataset)**: tải từ ScienceDB / HuggingFace mirror hoặc nhập thư mục
   cục bộ, chuẩn hóa về cấu trúc YOLOv8/RT-DETR (`images/`, `labels/`, `data.yaml` với lớp `smoke`).
3. **Himawari-9 Optical RGB (mảnh `S0410`, `S0510`, kênh `B03/B02/B01` + `B04`)**:
   kéo ảnh quang học toàn Việt Nam theo chu kỳ 10 phút phục vụ phát hiện luồng khói từ quỹ đạo địa tĩnh.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests

from ml_pipeline.core.config.settings import SMOKE_DET_DATA_DIR, SYNCED_DATA_DIR
from ml_pipeline.core.constants import DEFAULT_BBOX
from ml_pipeline.core.schemas.multimodal_schema import validate_multimodal_df
from ml_pipeline.core.utils.checkpoint_manager import CheckpointManager
from ml_pipeline.sync.temporal_aligner import (
    assign_causal_issue_date,
    format_slot_id,
    load_grid_metadata,
    snap_to_10m_slot_utc,
    utc_to_ict,
)

FIGLIB_INDEX_URL = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/index.html"
FIGLIB_BASE_URL = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/"
FASDD_SCIENCEDB_DOI = "10.57760/sciencedb.j00104.00103"
FASDD_GITHUB_REPO = "https://github.com/openrsgis/FASDD"
FASDD_HF_DATASET_ID = "seawsurf/fire_smoke_dataset_fasdd_cv"


class _HrefParser(HTMLParser):
    """Trích các liên kết `<a href=...>` đơn giản từ trang mục lục HTML tĩnh."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.hrefs.append(v)


def estimate_solar_elevation_deg(lat_deg: float, lon_deg: float, utc_dt: datetime) -> float:
    """Ước lượng góc nâng mặt trời (độ) để lọc ảnh ban đêm khi chạy kênh RGB quang học."""
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=timezone.utc)
    else:
        utc_dt = utc_dt.astimezone(timezone.utc)
    doy = utc_dt.timetuple().tm_yday
    hour_utc = utc_dt.hour + utc_dt.minute / 60.0 + utc_dt.second / 3600.0
    decl = math.radians(23.44) * math.sin(math.radians((360.0 / 365.0) * (doy - 81)))
    solar_time = hour_utc + lon_deg / 15.0
    hour_angle = math.radians(15.0 * (solar_time - 12.0))
    lat_rad = math.radians(lat_deg)
    sin_elev = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(hour_angle)
    )
    return float(math.degrees(math.asin(max(-1.0, min(1.0, sin_elev)))))


def parse_figlib_index_html(html: str, base_url: str = FIGLIB_BASE_URL) -> list[dict[str, str]]:
    """Phân tích HTML mục lục HPWREN FIgLib thành danh sách các chuỗi sự kiện cháy."""
    parser = _HrefParser()
    parser.feed(html)
    sequences: list[dict[str, str]] = []
    seen: set[str] = set()
    for href in parser.hrefs:
        clean = href.strip()
        if clean.startswith(("http://", "https://", "?", "/", "..")):
            continue
        if clean.lower().startswith("tar/") or clean.lower() == "tar":
            continue
        if clean.endswith("/index.html"):
            seq_name = clean[: -len("/index.html")].strip("/")
            seq_href = clean
        elif clean.endswith("/"):
            seq_name = clean.rstrip("/")
            seq_href = clean
        else:
            continue
        if not seq_name or seq_name in seen:
            continue
        seen.add(seq_name)
        sequences.append(
            {
                "sequence_id": seq_name,
                "url": urljoin(base_url, seq_href),
            }
        )
    return sequences


def parse_figlib_sequence_frames(html: str, sequence_id: str, seq_url: str) -> list[dict[str, Any]]:
    """Phân tích các khung hình `.jpg` và nhãn thời gian so với thời điểm bùng cháy (t=0)."""
    parser = _HrefParser()
    parser.feed(html)
    frames: list[dict[str, Any]] = []
    # Tên file FIgLib chuẩn có offset giây/phút như `..._+00120.jpg` hoặc `...-00300.jpg`
    offset_re = re.compile(r"([+-]\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
    img_hrefs = [
        h for h in parser.hrefs if h.lower().endswith((".jpg", ".jpeg", ".png")) and not h.startswith("?")
    ]
    img_hrefs = sorted(dict.fromkeys(img_hrefs))
    n = len(img_hrefs)
    for idx, fname in enumerate(img_hrefs):
        m = offset_re.search(fname)
        if m:
            offset_sec = int(m.group(1))
            has_smoke = int(offset_sec >= 0)
        else:
            offset_sec = (idx - n // 2) * 60
            has_smoke = int(idx >= n // 2)
        frames.append(
            {
                "sequence_id": sequence_id,
                "frame_name": Path(fname).name,
                "frame_url": urljoin(seq_url, fname),
                "offset_sec": offset_sec,
                "has_smoke": has_smoke,
            }
        )
    frames.sort(key=lambda item: (int(item["offset_sec"]), str(item["frame_name"])))
    return frames


def crawl_figlib(
    out_dir: Path = SMOKE_DET_DATA_DIR / "figlib",
    max_sequences: int = 10,
    frames_per_sequence: int = 8,
    metadata_only: bool = False,
    timeout: int = 20,
) -> pd.DataFrame:
    """Tải chuỗi ảnh camera FIgLib từ HPWREN CDN (chia split theo sequence chống rò rỉ)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(FIGLIB_INDEX_URL, timeout=timeout)
    resp.raise_for_status()
    sequences = parse_figlib_index_html(resp.text)[:max_sequences]

    ckpt = CheckpointManager(out_dir / "figlib_checkpoint.json")
    all_rows: list[dict[str, Any]] = []

    for seq_idx, seq in enumerate(sequences):
        seq_id = seq["sequence_id"]
        split = "train" if (seq_idx % 10) < 7 else ("val" if (seq_idx % 10) < 9 else "test")
        try:
            seq_resp = requests.get(seq["url"], timeout=timeout)
            seq_resp.raise_for_status()
            frames = parse_figlib_sequence_frames(seq_resp.text, seq_id, seq["url"])
        except Exception:
            continue

        if not frames:
            continue

        # Lấy mẫu cân bằng trước và sau khi có khói
        neg = [f for f in frames if f["has_smoke"] == 0]
        pos = [f for f in frames if f["has_smoke"] == 1]
        half = max(1, frames_per_sequence // 2)
        chosen = neg[-half:] + pos[: frames_per_sequence - min(len(neg), half)]
        if len(chosen) < min(frames_per_sequence, len(frames)):
            step = max(1, len(frames) // frames_per_sequence)
            chosen = frames[::step][:frames_per_sequence]

        for fr in chosen:
            local_path = out_dir / "images" / split / seq_id / fr["frame_name"]
            status = "metadata_ready"
            if not metadata_only:
                key = f"{seq_id}/{fr['frame_name']}"
                if local_path.is_file() or ckpt.is_completed(key):
                    status = "cached"
                else:
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    img_r = requests.get(fr["frame_url"], timeout=timeout)
                    img_r.raise_for_status()
                    local_path.write_bytes(img_r.content)
                    ckpt.mark_completed(
                        key,
                        filepath=str(local_path),
                        records=1,
                        bytes_size=len(img_r.content),
                    )
                    status = "downloaded"

            all_rows.append(
                {
                    **fr,
                    "split": split,
                    "local_path": str(local_path) if not metadata_only else "",
                    "status": status,
                }
            )

    df = pd.DataFrame(all_rows)
    df.to_parquet(out_dir / "figlib_manifest.parquet", index=False)
    return df


def write_fasdd_yolo_config(out_dir: Path) -> Path:
    """Xuất tệp cấu hình `data.yaml` chuẩn cho YOLOv8 / RT-DETR (2 lớp: fire, smoke)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / "data.yaml"
    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: fire\n"
        "  1: smoke\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def prepare_fasdd_dataset(
    out_dir: Path = SMOKE_DET_DATA_DIR / "fasdd",
    local_fasdd_dir: Path | None = None,
    hf_max_samples: int = 200,
    download_from_hf: bool = False,
) -> dict[str, Any]:
    """Chuẩn hóa bộ dữ liệu FASDD cho YOLOv8/RT-DETR từ thư mục cục bộ hoặc HuggingFace mirror.

    Ghi chú nguồn gốc chính thức:
    - ScienceDB DOI: ``10.57760/sciencedb.j00104.00103``
    - OpenRSGIS GitHub: ``https://github.com/openrsgis/FASDD``
    - HuggingFace Mirror: ``seawsurf/fire_smoke_dataset_fasdd_cv``
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    yaml_path = write_fasdd_yolo_config(out_dir)

    imported_count = 0
    if local_fasdd_dir and local_fasdd_dir.exists():
        # Giải nén mọi archive .zip cục bộ nếu người dùng tải từ ScienceDB / Baidu / Drive
        for zpath in local_fasdd_dir.glob("*.zip"):
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(out_dir / "raw_extracted")
        # Liên kết / đếm ảnh & nhãn YOLO sẵn có nếu cấu trúc có thư mục `images/` và `labels/`
        for img_path in list(local_fasdd_dir.rglob("*.jpg")) + list(local_fasdd_dir.rglob("*.png")):
            if out_dir in img_path.parents:
                imported_count += 1
        status = "local_ready"
    elif download_from_hf:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Cần `pip install datasets huggingface_hub` để tải FASDD từ HuggingFace mirror, "
                f"hoặc tải thủ công từ ScienceDB ({FASDD_SCIENCEDB_DOI}) rồi truyền `--fasdd-dir`."
            ) from exc

        ds = load_dataset(FASDD_HF_DATASET_ID, split=f"train[:{hf_max_samples}]")
        for idx, sample in enumerate(ds):
            split = "train" if (idx % 10) < 8 else ("val" if (idx % 10) == 8 else "test")
            img = sample.get("image")
            if img is None:
                continue
            stem = f"fasdd_{idx:06d}"
            img.save(out_dir / "images" / split / f"{stem}.jpg")
            objects = sample.get("objects", {}) or {}
            bboxes = objects.get("bbox", [])
            cats = objects.get("category", [])
            w, h = img.size
            yolo_lines: list[str] = []
            for box, cat in zip(bboxes, cats):
                if len(box) != 4 or w <= 0 or h <= 0:
                    continue
                bx, by, bw, bh = box
                cx = max(0.0, min(1.0, (bx + bw / 2.0) / w))
                cy = max(0.0, min(1.0, (by + bh / 2.0) / h))
                nw = max(0.0, min(1.0, bw / w))
                nh = max(0.0, min(1.0, bh / h))
                cls_id = 1 if "smoke" in str(cat).lower() else 0
                yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
            imported_count += 1
        status = "downloaded_hf_mirror"
    else:
        status = "manifest_initialized"

    return {
        "dataset": "FASDD",
        "sciencedb_doi": FASDD_SCIENCEDB_DOI,
        "github_repo": FASDD_GITHUB_REPO,
        "hf_mirror": FASDD_HF_DATASET_ID,
        "yolo_yaml": str(yaml_path),
        "imported_images": imported_count,
        "status": status,
    }


def crawl_himawari_rgb_for_slot(
    slot_utc: datetime | str | None = None,
    out_dir: Path = SMOKE_DET_DATA_DIR / "himawari_rgb",
    sync_out_path: Path = SYNCED_DATA_DIR / "smoke_10m.parquet",
) -> pd.DataFrame:
    """Kéo ảnh quang học Himawari-9 RGB (`B03/B02/B01` mảnh `S0410`, `S0510`) cho 460 ô Việt Nam."""
    from ml_pipeline.ingestion.himawari_hsd import fetch_latest_slot_utc, fetch_vietnam_optical_rgb_patch

    if slot_utc is None:
        slot_dt = fetch_latest_slot_utc(bands=("B03", "B02", "B01"))
    else:
        slot_dt = snap_to_10m_slot_utc(slot_utc)[0].to_pydatetime()

    slot_id = format_slot_id(slot_dt)
    png_path = out_dir / f"H09_VN_RGB_{slot_id}.png"
    npz_path = out_dir / f"H09_VN_RGB_{slot_id}.npz"

    patch = fetch_vietnam_optical_rgb_patch(
        slot_utc=slot_dt,
        bbox=DEFAULT_BBOX,
        save_png_path=png_path,
        save_npz_path=npz_path,
    )

    grid_meta = load_grid_metadata()
    # Cổng kiểm tra ban ngày (trung tâm Việt Nam ~ 16°N, 106°E)
    solar_elev = estimate_solar_elevation_deg(16.0, 106.0, slot_dt)
    is_daylight = solar_elev >= 10.0

    # Tính độ phủ mây / phản xạ sáng cục bộ quanh mỗi ô lưới từ ảnh RGB đã chiếu về lưới
    albedo_rgb = patch["rgb_albedo"]  # shape (H, W, 3) trong [0, 1]
    lats = patch["grid_lats"]
    lons = patch["grid_lons"]

    rows: list[dict[str, Any]] = []
    ts_utc = pd.Timestamp(slot_dt).tz_convert("UTC")
    ts_ict = utc_to_ict(pd.DatetimeIndex([ts_utc]))[0]
    issue_date = str(assign_causal_issue_date(pd.DatetimeIndex([ts_utc])).iloc[0])

    for rec in grid_meta.itertuples(index=False):
        r_idx = int(np.argmin(np.abs(lats - rec.lat_center)))
        c_idx = int(np.argmin(np.abs(lons - rec.lon_center)))
        r0, r1 = max(0, r_idx - 2), min(albedo_rgb.shape[0], r_idx + 3)
        c0, c1 = max(0, c_idx - 2), min(albedo_rgb.shape[1], c_idx + 3)
        window_rgb = albedo_rgb[r0:r1, c0:c1, :]
        valid_mask = np.isfinite(window_rgb).all(axis=-1)
        if valid_mask.any() and is_daylight:
            mean_bright = float(np.mean(window_rgb[valid_mask]))
            cloud_frac = float(np.mean(np.min(window_rgb[valid_mask], axis=-1) > 0.35))
            qflag = "cloudy" if cloud_frac >= 0.70 else "ok"
        elif not is_daylight:
            mean_bright = 0.0
            cloud_frac = 0.0
            qflag = "night_ir_only"
        else:
            mean_bright = 0.0
            cloud_frac = 1.0
            qflag = "missing"

        rows.append(
            {
                "grid_id": rec.grid_id,
                "slot_10m_utc": ts_utc,
                "timestamp_10m_ict": ts_ict,
                "issue_date": issue_date,
                "source": "himawari9_rgb",
                "smoke_prob": 0.0,  # Sẽ được suy luận bởi Model 2 (YOLOv8/ViT) ở Giai đoạn 3
                "smoke_box_count": 0,
                "max_box_conf": 0.0,
                "cloud_fraction": round(cloud_frac, 4),
                "artifact_path": str(png_path),
                "quality_flag": qflag if mean_bright >= 0 else "missing",
            }
        )

    out_df = validate_multimodal_df(pd.DataFrame(rows), "smoke_obs_10m", strict=True)
    sync_out_path.parent.mkdir(parents=True, exist_ok=True)
    if sync_out_path.is_file():
        prev = pd.read_parquet(sync_out_path)
        combined = pd.concat([prev[prev["slot_10m_utc"] != ts_utc], out_df], ignore_index=True)
        combined.to_parquet(sync_out_path, index=False)
    else:
        out_df.to_parquet(sync_out_path, index=False)
    return out_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model 2 Smoke Dataset & Himawari-9 RGB Crawler")
    parser.add_argument("--source", choices=["all", "figlib", "fasdd", "himawari_rgb"], default="all")
    parser.add_argument("--figlib-sequences", type=int, default=8)
    parser.add_argument("--figlib-frames-per-seq", type=int, default=6)
    parser.add_argument("--fasdd-dir", type=Path, default=None)
    parser.add_argument("--download-fasdd-hf", action="store_true")
    parser.add_argument("--himawari-slot", type=str, default=None, help="ISO UTC hoặc None để lấy slot mới nhất")
    parser.add_argument("--metadata-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source in ("all", "figlib"):
        df_fig = crawl_figlib(
            max_sequences=args.figlib_sequences,
            frames_per_sequence=args.figlib_frames_per_seq,
            metadata_only=args.metadata_only,
        )
        print(f"[Model 2 FIgLib] Crawled {len(df_fig)} frames across {df_fig['sequence_id'].nunique() if not df_fig.empty else 0} sequences.")
    if args.source in ("all", "fasdd"):
        info = prepare_fasdd_dataset(
            local_fasdd_dir=args.fasdd_dir,
            download_from_hf=args.download_fasdd_hf,
        )
        print("[Model 2 FASDD]", info)
    if args.source in ("all", "himawari_rgb") and not args.metadata_only:
        df_h9 = crawl_himawari_rgb_for_slot(slot_utc=args.himawari_slot)
        print(f"[Model 2 Himawari-9 RGB] Synced {len(df_h9)} grid rows -> {SYNCED_DATA_DIR / 'smoke_10m.parquet'}")


if __name__ == "__main__":
    main()
