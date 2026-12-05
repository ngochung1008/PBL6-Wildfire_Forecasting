"""Shared JMA Himawari-9 HSD S3 Client, Binary Unpacker, GEOS Projector & Radiometric Calibrator.

Phục vụ đồng thời Model 2 (ảnh quang học B01/B02/B03/B04 mảnh S0410, S0510)
và Model 3 (ảnh hồng ngoại B07 3.9µm & B13 10.4µm chu kỳ 10 phút) từ AWS Open Data
(`s3://noaa-himawari9`, truy cập HTTPS công khai không cần API key).
"""

from __future__ import annotations

import bz2
import struct
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

from ml_pipeline.core.constants import DEFAULT_BBOX

HIMAWARI9_S3_BASE = "https://noaa-himawari9.s3.amazonaws.com"
_S3_XML_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

# Hằng số vật lý Planck chuẩn SI (JMA AHI HSD User's Guide)
_H_PLANCK = 6.62606957e-34
_C_LIGHT = 2.99792458e8
_K_BOLTZ = 1.3806488e-23

# Mảnh quét chuẩn bao phủ toàn bộ lãnh thổ Việt Nam (lat ~8°N..24°N, lon ~102°E..110°E)
VIETNAM_HSD_SEGMENTS: tuple[str, ...] = ("S0410", "S0510")

# Độ phân giải danh định trong tên file NOAA AWS S3
BAND_RES_TAG: dict[str, str] = {
    "B01": "R10",
    "B02": "R10",
    "B03": "R05",
    "B04": "R10",
    "B05": "R20",
    "B06": "R20",
    "B07": "R20",
    "B08": "R20",
    "B09": "R20",
    "B10": "R20",
    "B11": "R20",
    "B12": "R20",
    "B13": "R20",
    "B14": "R20",
    "B15": "R20",
    "B16": "R20",
}


def list_s3_keys(prefix: str, timeout: int = 20) -> list[str]:
    """Liệt kê khóa đối tượng từ AWS S3 Himawari-9 theo prefix (không cần boto3)."""
    url = f"{HIMAWARI9_S3_BASE}/?list-type=2&prefix={prefix}"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return [el.text for el in root.findall(".//s3:Key", _S3_XML_NS) if el.text]


def build_hsd_segment_key(
    slot_utc: datetime,
    band: str,
    segment: str,
) -> str:
    """Xây dựng key S3 chuẩn cho 1 mảnh quét Himawari-9 HSD."""
    band_u = band.upper()
    res = BAND_RES_TAG.get(band_u, "R20")
    dt = slot_utc.astimezone(timezone.utc)
    ymd = dt.strftime("%Y%m%d")
    hm = dt.strftime("%H%M")
    return (
        f"AHI-L1b-FLDK/{dt:%Y/%m/%d/%H%M}/"
        f"HS_H09_{ymd}_{hm}_{band_u}_FLDK_{res}_{segment}.DAT.bz2"
    )


def fetch_latest_slot_utc(
    bands: tuple[str, ...] = ("B07", "B13"),
    segments: tuple[str, ...] = VIETNAM_HSD_SEGMENTS,
    lookback_hours: int = 12,
    timeout: int = 20,
) -> datetime:
    """Tìm mốc 10 phút UTC gần nhất có đầy đủ tất cả kênh và mảnh S0410/S0510 trên S3."""
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    now_utc -= timedelta(minutes=now_utc.minute % 10)

    # Kiểm tra lùi từng giờ (nhờ list theo prefix YYYY/MM/DD/HH chỉ tốn <= 12 HTTP requests)
    checked_hours: set[str] = set()
    for step_h in range(lookback_hours + 1):
        probe_dt = now_utc - timedelta(hours=step_h)
        hour_prefix = f"AHI-L1b-FLDK/{probe_dt:%Y/%m/%d/%H}"
        if hour_prefix in checked_hours:
            continue
        checked_hours.add(hour_prefix)
        try:
            keys = list_s3_keys(hour_prefix, timeout=timeout)
        except Exception:
            continue
        if not keys:
            continue

        # Nhóm theo YYYYMMDD_HHMM và tìm slot mới nhất đủ mọi band + segment
        key_set = set(keys)
        slots_in_hour = sorted(
            {parts[4] for k in keys if len(parts := k.split("/")) >= 6},
            reverse=True,
        )
        for hhmm in slots_in_hour:
            candidate_dt = probe_dt.replace(hour=int(hhmm[:2]), minute=int(hhmm[2:4]))
            all_present = all(
                build_hsd_segment_key(candidate_dt, b, seg) in key_set
                for b in bands
                for seg in segments
            )
            if all_present:
                return candidate_dt

    raise RuntimeError(
        f"Không tìm thấy slot Himawari-9 đủ kênh {bands} mảnh {segments} trong {lookback_hours}h gần đây."
    )


def parse_hsd_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Giải mã đầy đủ phần đầu Block 1..11 và mảng ảnh uint16 theo chuẩn JMA HSD."""
    pos = 0
    blocks: dict[int, bytes] = {}
    for _ in range(11):
        if pos + 3 > len(raw_bytes):
            break
        bnum, blen = struct.unpack_from("<BH", raw_bytes, pos)
        if blen < 3 or pos + blen > len(raw_bytes):
            raise ValueError(f"Corrupt HSD block {bnum}: len={blen} at pos={pos}")
        blocks[bnum] = raw_bytes[pos : pos + blen]
        pos += blen

    b1, b2, b3, b5, b7 = blocks[1], blocks[2], blocks[3], blocks[5], blocks[7]
    sat_name = b1[6:22].split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
    total_hdr_len, data_len = struct.unpack_from("<II", b1, 70)
    bpp, ncol, nline = struct.unpack_from("<HHH", b2, 3)
    sub_lon, cfac, lfac, coff, loff, rs, req, rpol = struct.unpack_from("<dIIffddd", b3, 3)
    band_num, wave_um, valid_bits, error_px, outside_px = struct.unpack_from("<HdHHH", b5, 3)
    gain, offset = struct.unpack_from("<dd", b5, 19)
    tail6 = struct.unpack_from("<6d", b5, 35)
    seg_total, seg_num, first_line = struct.unpack_from("<BBH", b7, 3)

    expected_bytes = int(ncol) * int(nline) * 2
    if total_hdr_len + expected_bytes > len(raw_bytes):
        raise ValueError(
            f"Truncated HSD payload: need {total_hdr_len + expected_bytes}, got {len(raw_bytes)}"
        )

    dn = np.frombuffer(
        raw_bytes, dtype="<u2", count=int(ncol) * int(nline), offset=total_hdr_len
    ).reshape((nline, ncol))

    return {
        "sat_name": sat_name,
        "total_hdr_len": int(total_hdr_len),
        "data_len": int(data_len),
        "bpp": int(bpp),
        "ncol": int(ncol),
        "nline": int(nline),
        "sub_lon": float(sub_lon),
        "cfac": int(cfac),
        "lfac": int(lfac),
        "coff": float(coff),
        "loff": float(loff),
        "rs": float(rs),
        "req": float(req),
        "rpol": float(rpol),
        "band_num": int(band_num),
        "wave_um": float(wave_um),
        "valid_bits": int(valid_bits),
        "error_px": int(error_px),
        "outside_px": int(outside_px),
        "gain": float(gain),
        "offset": float(offset),
        "tail6": tuple(float(x) for x in tail6),
        "seg_total": int(seg_total),
        "seg_num": int(seg_num),
        "first_line": int(first_line),
        "dn": dn,
    }


def calibrate_hsd_to_physical(parsed: dict[str, Any]) -> np.ndarray:
    """Chuyển đổi Count (DN) sang Albedo [0, 1] (B01..B06) hoặc Độ sáng Kelvin (B07..B16)."""
    dn = parsed["dn"]
    invalid = (dn == parsed["error_px"]) | (dn == parsed["outside_px"])
    radiance = parsed["gain"] * dn.astype(np.float64) + parsed["offset"]

    if parsed["band_num"] <= 6:
        # tail6[0] là hệ số quy đổi Radiance -> Albedo (c_albedo)
        rad_to_alb = parsed["tail6"][0]
        albedo = rad_to_alb * radiance
        albedo = np.where(invalid | (radiance < 0.0), np.nan, np.clip(albedo, 0.0, 1.2))
        return albedo.astype(np.float32)

    # Kênh hồng ngoại (B07..B16): đảo hàm Planck + hiệu chỉnh bậc 2 c0 + c1*Te + c2*Te^2
    c0, c1, c2 = parsed["tail6"][:3]
    lam_m = parsed["wave_um"] * 1e-6
    # Bức xạ phổ trong HSD có đơn vị W m^-2 sr^-1 um^-1 -> nhân 1e6 ra W m^-3 sr^-1
    i_si = np.where(invalid | (radiance <= 1e-9), np.nan, radiance * 1e6)
    p1 = (2.0 * _H_PLANCK * (_C_LIGHT**2)) / (lam_m**5)
    p2 = (_H_PLANCK * _C_LIGHT) / (_K_BOLTZ * lam_m)

    with np.errstate(invalid="ignore", divide="ignore"):
        te = p2 / np.log((p1 / i_si) + 1.0)
        tb = c0 + c1 * te + c2 * (te**2)
    return tb.astype(np.float32)


def geos_latlon_to_global_pixel(
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    header: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chiếu tọa độ (lat, lon) về tọa độ pixel 1-based `(col, global_line)` của Himawari GEOS."""
    lat_r = np.radians(np.asarray(lats_deg, dtype=np.float64))
    dlon_r = np.radians(np.asarray(lons_deg, dtype=np.float64) - header["sub_lon"])

    req = header["req"]
    rpol = header["rpol"]
    rs = header["rs"]
    e2 = (req**2 - rpol**2) / (req**2)
    r_ratio2 = (rpol / req) ** 2

    c_lat = np.arctan(r_ratio2 * np.tan(lat_r))
    cos_c = np.cos(c_lat)
    sin_c = np.sin(c_lat)
    re = rpol / np.sqrt(1.0 - e2 * (cos_c**2))

    r1 = rs - re * cos_c * np.cos(dlon_r)
    r2 = -re * cos_c * np.sin(dlon_r)
    r3 = re * sin_c
    rn = np.sqrt(r1**2 + r2**2 + r3**2)

    visible = (r1 > 0.0) & (re * (rs * np.cos(c_lat) * np.cos(dlon_r) - re) > 0.0)
    # Với Việt Nam (lon < 140.7°E): dlon < 0 -> r2 > 0 -> góc x = arctan(-r2/r1) < 0 -> col < coff
    x_deg = np.degrees(np.arctan2(-r2, r1))
    # Bắc bán cầu (lat > 0 -> r3 > 0): y = arcsin(-r3/rn) < 0 -> line < loff
    y_deg = np.degrees(np.arcsin(np.clip(-r3 / rn, -1.0, 1.0)))

    scale = 2.0 ** (-16)
    col_1b = header["coff"] + np.round(x_deg * scale * header["cfac"])
    line_1b = header["loff"] + np.round(y_deg * scale * header["lfac"])
    return col_1b, line_1b, visible


def download_and_stitch_segments(
    slot_utc: datetime,
    band: str,
    segments: tuple[str, ...] = VIETNAM_HSD_SEGMENTS,
    cache_dir: Path | None = None,
    timeout: int = 35,
) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Tải, giải nén và hiệu chuẩn radiometric cho các mảnh S0410/S0510 của 1 kênh Himawari-9."""
    results: list[tuple[dict[str, Any], np.ndarray]] = []
    for seg in segments:
        key = build_hsd_segment_key(slot_utc, band, seg)
        cache_path = (cache_dir / Path(key).name) if cache_dir is not None else None
        if cache_path is not None and cache_path.is_file():
            compressed = cache_path.read_bytes()
        else:
            url = f"{HIMAWARI9_S3_BASE}/{key}"
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            compressed = resp.content
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(compressed)

        raw = bz2.decompress(compressed)
        parsed = parse_hsd_bytes(raw)
        phys = calibrate_hsd_to_physical(parsed)
        # Xóa mảng DN thô khỏi dict trả về để tiết kiệm RAM
        hdr = {k: v for k, v in parsed.items() if k != "dn"}
        results.append((hdr, phys))
    return results


def resample_segments_to_latlon_grid(
    seg_arrays: list[tuple[dict[str, Any], np.ndarray]],
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
) -> np.ndarray:
    """Nội suy điểm gần nhất các mảnh HSD về lưới đều `(len(grid_lats), len(grid_lons))`."""
    lon_2d, lat_2d = np.meshgrid(grid_lons, grid_lats)
    out = np.full(lat_2d.shape, np.nan, dtype=np.float32)

    for hdr, phys in seg_arrays:
        col_1b, line_1b, visible = geos_latlon_to_global_pixel(lat_2d, lon_2d, hdr)
        c0 = col_1b.astype(np.int64) - 1
        r0 = line_1b.astype(np.int64) - int(hdr["first_line"])
        in_seg = (
            visible
            & (r0 >= 0)
            & (r0 < hdr["nline"])
            & (c0 >= 0)
            & (c0 < hdr["ncol"])
        )
        if in_seg.any():
            out[in_seg] = phys[r0[in_seg], c0[in_seg]]
    return out


def unpack_bbox(bbox: tuple[float, float, float, float] | dict[str, float]) -> tuple[float, float, float, float]:
    """Chuẩn hóa `bbox` dạng tuple `(lon_min, lat_min, lon_max, lat_max)` hoặc dict."""
    if isinstance(bbox, dict):
        return (
            float(bbox["lon_min"]),
            float(bbox["lat_min"]),
            float(bbox["lon_max"]),
            float(bbox["lat_max"]),
        )
    lon_min, lat_min, lon_max, lat_max = bbox
    return float(lon_min), float(lat_min), float(lon_max), float(lat_max)


def fetch_vietnam_optical_rgb_patch(
    slot_utc: datetime,
    bbox: tuple[float, float, float, float] | dict[str, float] = DEFAULT_BBOX,
    step_deg: float = 0.02,
    cache_dir: Path | None = None,
    save_png_path: Path | None = None,
    save_npz_path: Path | None = None,
) -> dict[str, Any]:
    """Tải và hợp nhất ảnh quang học Himawari-9 True-Color RGB (`B03/B02/B01`) toàn Việt Nam."""
    lon_min, lat_min, lon_max, lat_max = unpack_bbox(bbox)
    grid_lats = np.arange(lat_max, lat_min - 1e-6, -step_deg, dtype=np.float64)
    grid_lons = np.arange(lon_min, lon_max + 1e-6, step_deg, dtype=np.float64)

    r_segs = download_and_stitch_segments(slot_utc, "B03", cache_dir=cache_dir)
    g_segs = download_and_stitch_segments(slot_utc, "B02", cache_dir=cache_dir)
    b_segs = download_and_stitch_segments(slot_utc, "B01", cache_dir=cache_dir)

    r_grid = resample_segments_to_latlon_grid(r_segs, grid_lats, grid_lons)
    g_grid = resample_segments_to_latlon_grid(g_segs, grid_lats, grid_lons)
    b_grid = resample_segments_to_latlon_grid(b_segs, grid_lats, grid_lons)
    rgb = np.stack([r_grid, g_grid, b_grid], axis=-1)

    if save_png_path is not None:
        save_png_path.parent.mkdir(parents=True, exist_ok=True)
        vis = np.nan_to_num(rgb, nan=0.0)
        # Kéo giãn gamma 2.2 chuẩn ảnh vệ tinh quang học để hiển thị luồng khói rõ nét
        vis = np.power(np.clip(vis / 0.85, 0.0, 1.0), 1.0 / 2.2)
        Image.fromarray((vis * 255.0).astype(np.uint8), mode="RGB").save(save_png_path)

    if save_npz_path is not None:
        save_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_npz_path, rgb=rgb, grid_lats=grid_lats, grid_lons=grid_lons)

    return {
        "slot_utc": slot_utc.astimezone(timezone.utc),
        "rgb_albedo": rgb,
        "grid_lats": grid_lats,
        "grid_lons": grid_lons,
    }


def fetch_vietnam_thermal_ir_patch(
    slot_utc: datetime,
    bbox: tuple[float, float, float, float] | dict[str, float] = DEFAULT_BBOX,
    step_deg: float = 0.02,
    cache_dir: Path | None = None,
    save_npz_path: Path | None = None,
) -> dict[str, Any]:
    """Tải và tính `BT_B07 (3.9µm)`, `BT_B13 (10.4µm)`, và `delta_BT = B07 - B13` toàn Việt Nam."""
    lon_min, lat_min, lon_max, lat_max = unpack_bbox(bbox)
    grid_lats = np.arange(lat_max, lat_min - 1e-6, -step_deg, dtype=np.float64)
    grid_lons = np.arange(lon_min, lon_max + 1e-6, step_deg, dtype=np.float64)

    b07_segs = download_and_stitch_segments(slot_utc, "B07", cache_dir=cache_dir)
    b13_segs = download_and_stitch_segments(slot_utc, "B13", cache_dir=cache_dir)

    bt_b07 = resample_segments_to_latlon_grid(b07_segs, grid_lats, grid_lons)
    bt_b13 = resample_segments_to_latlon_grid(b13_segs, grid_lats, grid_lons)
    delta_bt = (bt_b07 - bt_b13).astype(np.float32)

    if save_npz_path is not None:
        save_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_npz_path,
            bt_b07_k=bt_b07,
            bt_b13_k=bt_b13,
            delta_bt_k=delta_bt,
            grid_lats=grid_lats,
            grid_lons=grid_lons,
        )

    return {
        "slot_utc": slot_utc.astimezone(timezone.utc),
        "bt_b07_k": bt_b07,
        "bt_b13_k": bt_b13,
        "delta_bt_k": delta_bt,
        "grid_lats": grid_lats,
        "grid_lons": grid_lons,
    }
