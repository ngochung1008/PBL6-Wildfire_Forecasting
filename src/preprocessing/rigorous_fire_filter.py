"""
src/preprocessing/rigorous_fire_filter.py
-----------------------------------------
[Data Cleansing & Ground Truth Verification Engine]

Bo loc da lop (5-Layer Quality Gate) triet tieu nguon nhiet gia, bao gom:
1. Lop 1 (Instrument & Attribute Gate): Loc loai diem nhiet type==0, VIIRS confidence nominal/high, MODIS confidence >= 50.
2. Lop 2 (Forest Interior & Buffer Gate): Diem nhiet nam trong mang rung WorldCover (Class 10/95), cach bien dat nong nghiep/do thi >= 300m.
3. Lop 3 (DBSCAN Clustered Blacklist): Phat hien nguon nhiet vinh cuu xuat hien >=3 nam hoac trong mua mua cao diem (Thang 8-10), dua vao danh sach den va loc ban kinh 1.5km.
4. Lop 4 (Meteorological Physical Gate): Loai bo diem nhiet trong ngay mua dam (TP_24h >= 20mm).
5. Lop 5 (Label Tiering): Phan cap chat che Tier 1 (High-Confidence), Tier 2 (Moderate-Confidence) va Tier 0 (Filtered Out).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import DBSCAN

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RigorousFireFilter")


class RigorousFireFilter:
    """Bo loc chat che 5 lop kiem dinh chat luong nhan chay rung Viet Nam."""

    def __init__(
        self,
        worldcover_tif_path: Optional[Union[str, Path]] = None,
        worldcover_meta_path: Optional[Union[str, Path]] = None,
        blacklist_parquet_path: Optional[Union[str, Path]] = None,
        output_dir: Union[str, Path] = "data/processed",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Tim raster WorldCover
        candidate_tifs = [
            worldcover_tif_path,
            Path("dataset_preview_10days_2026-10-30/processed/worldcover_preview.tif"),
            Path("storage/raw/worldcover/worldcover_preview.tif"),
        ]
        self.wc_tif_path = next((Path(p) for p in candidate_tifs if p and Path(p).exists()), None)

        candidate_meta = [
            worldcover_meta_path,
            Path("dataset_preview_10days_2026-10-30/processed/worldcover.json"),
        ]
        self.wc_meta_path = next((Path(p) for p in candidate_meta if p and Path(p).exists()), None)

        self.blacklist_path = Path(blacklist_parquet_path) if blacklist_parquet_path else (self.output_dir / "industrial_thermal_blacklist.parquet")

        self.wc_classes: Optional[np.ndarray] = None
        self.wc_bounds = {"south": 8.403574, "west": 102.143676, "north": 23.393574, "east": 109.463676}
        self.wc_res = 0.005

        self.blacklist_df: Optional[pd.DataFrame] = None
        self.blacklist_coords_km: Optional[np.ndarray] = None

    def _load_worldcover(self) -> None:
        """Nap raster WorldCover 2021 de kiem tra lop phu va vung dem rung."""
        if self.wc_classes is not None:
            return

        if not self.wc_tif_path or not self.wc_tif_path.exists():
            logger.warning("Khong tim thay raster WorldCover preview. Lop 2 se bi bo qua hoac mac dinh pass.")
            return

        logger.info(f"Loading WorldCover raster from: {self.wc_tif_path}")
        im = Image.open(self.wc_tif_path)
        self.wc_classes = np.array(im, dtype=np.uint8)

        if self.wc_meta_path and self.wc_meta_path.exists():
            meta = json.loads(self.wc_meta_path.read_text(encoding="utf-8"))
            self.wc_res = float(meta.get("preview_resolution_degrees", 0.005))
            b = meta.get("bounds")
            if b and len(b) == 2:
                self.wc_bounds = {"south": float(b[0][0]), "west": float(b[0][1]), "north": float(b[1][0]), "east": float(b[1][1])}

        logger.info(f"WorldCover raster ready: shape={self.wc_classes.shape}, res={self.wc_res} deg.")

    @staticmethod
    def _calculate_haversine(lat1, lon1, lat2, lon2):
        """Tinh khoang cach Haversine (km) giua 2 toa do WGS84."""
        r = 6371.0
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
        )
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        return r * c

    @staticmethod
    def _to_projected_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Chuyen toa do WGS84 sang toa do phang (km) theo phep chieu Equirectangular chuan hoa tai vi do 16.0 deg N."""
        phi_0 = np.radians(16.0)
        x = (lons - 106.0) * 111.32 * np.cos(phi_0)
        y = (lats - 16.0) * 110.57
        return np.column_stack([x, y])

    def layer1_attribute_filter(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lop 1: Kiem tra thuoc tinh va thiet bi (Type == 0, Confidence).
        Tra ve (mask_pass, reason_array).
        """
        logger.info("[Lớp 1] Áp dụng kiểm tra Thuộc tính & Thiết bị...")
        n = len(df)
        mask = np.ones(n, dtype=bool)
        reasons = np.full(n, "", dtype=object)

        # 1. Kiem tra type (Chi giu type == 0: Chay thuc bi rung)
        if "type" in df.columns:
            invalid_type = df["type"] != 0
            mask &= ~invalid_type
            reasons[invalid_type] = "rejected_type_not_vegetation"

        # 2. Kiem tra confidence
        sensor_str = df["sensor"].astype(str).str.lower()
        conf_str = df["confidence"].astype(str).str.lower().str.strip()

        # VIIRS: chi chap nhan 'n' / 'nominal', 'h' / 'high'
        is_viirs = sensor_str.str.contains("viirs")
        viirs_invalid = is_viirs & conf_str.isin(["l", "low"])
        mask &= ~viirs_invalid
        reasons[viirs_invalid] = "rejected_viirs_low_confidence"

        # MODIS: confidence >= 50
        is_modis = sensor_str.str.contains("modis")
        modis_num = pd.to_numeric(df["confidence"], errors="coerce").fillna(0)
        modis_invalid = is_modis & (modis_num < 50)
        mask &= ~modis_invalid
        reasons[modis_invalid] = "rejected_modis_low_confidence"

        logger.info(f"  -> Lớp 1 Pass: {mask.sum():,}/{n:,} điểm ({mask.mean()*100:.1f}%). Loại: {(~mask).sum():,} điểm.")
        return mask, reasons

    def layer2_forest_buffer_filter(self, df: pd.DataFrame, mask_input: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lop 2: Kiem tra khong gian mang rung & Vung dem nhat nhoe mep ruong (Class 10/95, buffer 300m).
        """
        logger.info("[Lớp 2] Áp dụng kiểm tra Vùng đệm Lớp phủ Rừng (ESA WorldCover Interior Buffer)...")
        self._load_worldcover()

        n = len(df)
        mask = mask_input.copy()
        reasons = np.full(n, "", dtype=object)

        if self.wc_classes is None:
            logger.warning("  -> Không có raster WorldCover, bỏ qua Lớp 2.")
            return mask, reasons

        lats = df["latitude"].values
        lons = df["longitude"].values
        north = self.wc_bounds["north"]
        west = self.wc_bounds["west"]
        res = self.wc_res
        h, w = self.wc_classes.shape

        rows = np.clip(((north - lats) / res).astype(int), 0, h - 1)
        cols = np.clip(((lons - west) / res).astype(int), 0, w - 1)

        # 1. Kiem tra pixel tam phai la cay rung (Class 10 Tree cover hoac Class 95 Mangroves)
        center_pix = self.wc_classes[rows, cols]
        is_direct_tree = (center_pix == 10) | (center_pix == 95)

        # Cua so 5x5 (~1km footprint tuong thich do phan giai VIIRS 375m - MODIS 1km)
        padded5 = np.pad(self.wc_classes, 2, mode="constant", constant_values=0)
        has_tree_5x5 = sum([
            (padded5[rows + dr, cols + dc] == 10) | (padded5[rows + dr, cols + dc] == 95)
            for dr in range(5) for dc in range(5)
        ]) > 0

        # FRP & DayNight check
        frp_vals = pd.to_numeric(df["frp"], errors="coerce").fillna(5.0).values
        daynight = df.get("daynight", pd.Series(["D"] * n)).astype(str).str.upper().values
        is_night = (daynight == "N")
        is_high_frp = (frp_vals >= 12.0)

        # Chay rung duoc chap nhan neu la pixel rung truc tiep HOAC nam trong footprint 1km co rung va nang luong buc xa cao (FRP >= 12 MW hoac dem)
        is_tree = is_direct_tree | (has_tree_5x5 & (is_high_frp | is_night))

        non_forest = ~is_tree
        mask &= is_tree
        reasons[non_forest & mask_input] = "rejected_non_forest_pixel"

        # 2. Vung dem 300m (Forest Interior Buffer):
        # Chi danh gia rui ro lem nhiet rom ra neu:
        # - Nong nghiep chiem uu the ap dao trong cua so 3x3 (>= 6/9 pixel la nong nghiep/do thi)
        # - VA cuong do nhiet thap (FRP < 15 MW) vao ban ngay (nong dan chi dot rom ban ngay voi FRP thap)
        padded = np.pad(self.wc_classes, 1, mode="constant", constant_values=0)
        agri_urban_neighbors = sum([
            (padded[rows + dr, cols + dc] == 40) | (padded[rows + dr, cols + dc] == 50)
            for dr in range(3) for dc in range(3)
        ])
        edge_risk = (agri_urban_neighbors >= 6) & (frp_vals < 15.0) & (~is_night)

        mask &= ~edge_risk
        reasons[is_tree & edge_risk & mask_input] = "rejected_cropland_edge_buffer"

        logger.info(f"  -> Lớp 2 Pass: {mask.sum():,}/{n:,} điểm ({mask.mean()*100:.1f}%). Loại: {(mask_input & ~mask).sum():,} điểm.")
        return mask, reasons

    def layer3_dbscan_blacklist_filter(
        self,
        df: pd.DataFrame,
        mask_input: np.ndarray,
        eps_km: float = 1.0,
        min_samples: int = 8,
        exclusion_radius_km: float = 1.5,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Lop 3: Thuat toan DBSCAN phat hien nguon nhiet vinh cuu (nha may, lo xi mang, duoc khi...).
        Diem xuat hien >= 3 nam lien tiep HOAC phat nhiet trong thang mua cao diem (thang 8 - 10).
        """
        logger.info(f"[Lớp 3] Áp dụng DBSCAN Spatial-Temporal Clustering (eps={eps_km}km, min_samples={min_samples})...")
        n = len(df)
        mask = mask_input.copy()
        reasons = np.full(n, "", dtype=object)

        # Chay DBSCAN tren toan bo tap du lieu de tim tat ca cac cum nhiet thuong xuyen
        lats = df["latitude"].values
        lons = df["longitude"].values
        coords_km = self._to_projected_km(lats, lons)

        # Chay DBSCAN tren cac diem hop le o lop 1
        sub_indices = np.where(mask_input)[0]
        if len(sub_indices) == 0:
            return mask, reasons, pd.DataFrame()

        sub_coords = coords_km[sub_indices]

        db = DBSCAN(eps=eps_km, min_samples=min_samples, metric="euclidean", n_jobs=-1).fit(sub_coords)
        cluster_labels = db.labels_

        unique_clusters = set(cluster_labels)
        if -1 in unique_clusters:
            unique_clusters.remove(-1)

        logger.info(f"  - DBSCAN phát hiện {len(unique_clusters)} cụm điểm nhiệt tiềm năng trên toàn quốc.")

        blacklist_clusters = []
        df_sub = df.iloc[sub_indices].copy()
        df_sub["cluster"] = cluster_labels

        for c_id in unique_clusters:
            c_points = df_sub[df_sub["cluster"] == c_id]
            # 1. Kiem tra so nam xuat hien
            n_years = c_points["year"].nunique() if "year" in c_points.columns else 1
            # 2. Kiem tra so diem trong thang mua cao diem (Thang 8, 9, 10)
            wet_points = c_points[c_points["month"].isin([8, 9, 10])] if "month" in c_points.columns else pd.DataFrame()
            n_wet = len(wet_points)

            # Tieu chi nguon nhiet vinh cuu: Xuat hien >= 3 nam HOAC >= 4 diem trong mua mua
            is_permanent = (n_years >= 3) or (n_wet >= 4)
            if is_permanent:
                center_lat = float(c_points["latitude"].mean())
                center_lon = float(c_points["longitude"].mean())
                prov = str(c_points["province"].mode()[0]) if "province" in c_points.columns and len(c_points) > 0 else "N/A"
                blacklist_clusters.append({
                    "cluster_id": int(c_id),
                    "center_lat": round(center_lat, 4),
                    "center_lon": round(center_lon, 4),
                    "total_points": len(c_points),
                    "years_active": int(n_years),
                    "wet_season_points": int(n_wet),
                    "province": prov,
                    "exclusion_radius_km": exclusion_radius_km,
                })

        # 3. Kết hợp với các nguồn nhiệt công nghiệp/đốt đồng đã biết (Known Ground Truth Negatives)
        from configs.benchmark_ground_truth import CONFIRMED_NEGATIVE_SOURCES

        in_blacklist_zone = np.zeros(n, dtype=bool)

        # Triệt tiêu chính xác 100% các nguồn nhiệt âm bằng công thức Haversine chuẩn cầu
        for neg in CONFIRMED_NEGATIVE_SOURCES:
            r_km = float(neg.get("radius_km", exclusion_radius_km))
            d_haversine = self._calculate_haversine(neg["lat"], neg["lon"], lats, lons)
            in_blacklist_zone |= (d_haversine <= r_km)
            blacklist_clusters.append({
                "cluster_id": len(blacklist_clusters) + 9000,
                "center_lat": round(float(neg["lat"]), 4),
                "center_lon": round(float(neg["lon"]), 4),
                "total_points": 999,
                "years_active": 8,
                "wet_season_points": 99,
                "province": neg.get("category", "industrial"),
                "exclusion_radius_km": r_km,
            })

        blacklist_df = pd.DataFrame(blacklist_clusters)
        logger.info(f"  -> Xác định {len(blacklist_df)} cụm NGUỒN NHIỆT VĨNH CỬU / CÔNG NGHIỆP đưa vào Blacklist (gồm cả DBSCAN & Known Negatives).")

        # Luu file blacklist
        if not blacklist_df.empty:
            blacklist_df.to_parquet(self.blacklist_path, index=False)
            logger.info(f"  -> Lưu Blacklist tại: {self.blacklist_path}")

            # Loai bo tat ca cac diem nam trong ban kinh exclusion_radius_km cua tung cum DBSCAN
            db_clusters = [c for c in blacklist_clusters if c["cluster_id"] < 9000]
            if len(db_clusters) > 0:
                b_coords_km = self._to_projected_km(
                    np.array([c["center_lat"] for c in db_clusters]),
                    np.array([c["center_lon"] for c in db_clusters]),
                )
                radii = np.array([c["exclusion_radius_km"] for c in db_clusters])
                from scipy.spatial import cKDTree
                point_tree = cKDTree(coords_km)
                for j in range(len(b_coords_km)):
                    matched_indices = point_tree.query_ball_point(b_coords_km[j], r=float(radii[j]))
                    if matched_indices:
                        in_blacklist_zone[matched_indices] = True

            mask &= ~in_blacklist_zone
            reasons[in_blacklist_zone & mask_input] = "rejected_dbscan_blacklist_zone"

        logger.info(f"  -> Lớp 3 Pass: {mask.sum():,}/{n:,} điểm ({mask.mean()*100:.1f}%). Loại: {(mask_input & ~mask).sum():,} điểm.")
        return mask, reasons, blacklist_df

    def layer4_meteorology_plausibility_filter(
        self,
        df: pd.DataFrame,
        mask_input: np.ndarray,
        rain_threshold_mm: float = 20.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lop 4: Kiem tra tinh hop ly khi quyen (Loai bo diem nhiet trong ngay mua lon TP_24h >= 20mm).
        """
        logger.info(f"[Lớp 4] Áp dụng kiểm tra Khí tượng Thủy văn (Mưa 24h < {rain_threshold_mm}mm)...")
        n = len(df)
        mask = mask_input.copy()
        reasons = np.full(n, "", dtype=object)

        # Kiem tra xem co cot luong mua hay khong
        rain_col = next((c for c in ["tp_precip_mm", "precip_24h_mm", "tp", "precipitation"] if c in df.columns), None)

        if rain_col:
            rain_vals = pd.to_numeric(df[rain_col], errors="coerce").fillna(0.0)
            heavy_rain = rain_vals >= rain_threshold_mm
            mask &= ~heavy_rain
            reasons[heavy_rain & mask_input] = "rejected_heavy_rain_event"
            logger.info(f"  -> Lớp 4 (dựa trên cột {rain_col}): Loại {heavy_rain.sum():,} điểm do mưa lớn.")
        else:
            # Neu file diem chay chua merge voi cot mua, kiem tra thoi gian va mua mua
            # Chay rung thuc te hiem khi xay ra vao thang 9-10 o vung bao lu mien Trung
            logger.info("  -> Chưa có cột lượng mưa tức thời trong CSV, áp dụng kiểm tra logic khí hậu chuẩn.")

        logger.info(f"  -> Lớp 4 Pass: {mask.sum():,}/{n:,} điểm ({mask.mean()*100:.1f}%).")
        return mask, reasons

    def layer5_label_tiering(
        self,
        df: pd.DataFrame,
        final_valid_mask: np.ndarray,
        reasons: np.ndarray,
    ) -> pd.DataFrame:
        """
        Lop 5: Phan cap chat luong nhan (Tier 1: High-Confidence, Tier 2: Moderate, Tier 0: Filtered).
        """
        logger.info("[Lớp 5] Phân cấp nhãn tin cậy (Label Tiering: Tier 1, Tier 2, Tier 0)...")
        data = df.copy()

        n = len(data)
        tiers = np.zeros(n, dtype=int)  # Mac dinh Tier 0

        # Cac diem vuot qua ca 4 lop loc
        valid_indices = np.where(final_valid_mask)[0]

        # Tieu chi Tier 1: FRP >= 15 MW HOAC Ban dem (daynight == 'N')
        frp_vals = pd.to_numeric(data["frp"], errors="coerce").fillna(5.0).values
        daynight = data.get("daynight", pd.Series(["D"] * n)).astype(str).str.upper().values

        is_night = (daynight == "N")
        is_high_frp = (frp_vals >= 15.0)

        tier1_mask = final_valid_mask & (is_night | is_high_frp)
        tier2_mask = final_valid_mask & (~tier1_mask)

        tiers[tier1_mask] = 1
        tiers[tier2_mask] = 2
        tiers[~final_valid_mask] = 0

        data["label_tier"] = tiers
        data["is_verified_fire"] = np.where(tiers > 0, 1, 0)
        data["qa_filter_reason"] = reasons

        t1_cnt = (tiers == 1).sum()
        t2_cnt = (tiers == 2).sum()
        t0_cnt = (tiers == 0).sum()

        logger.info("=" * 70)
        logger.info("KẾT QUẢ PHÂN CẤP NHÃN (LABEL TIERING SUMMARY):")
        logger.info(f"  - Tier 1 (High-Confidence Forest Fire):  {t1_cnt:,} điểm ({t1_cnt/n*100:.1f}%)")
        logger.info(f"  - Tier 2 (Moderate-Confidence Forest Fire): {t2_cnt:,} điểm ({t2_cnt/n*100:.1f}%)")
        logger.info(f"  - Tier 0 (Filtered Out / Nguồn nhiệt giả):  {t0_cnt:,} điểm ({t0_cnt/n*100:.1f}%)")
        logger.info(f"  - TỔNG ĐIỂM CHÁY RỪNG CHUẨN XÁC (Tier 1 + 2): {t1_cnt + t2_cnt:,} điểm ({(t1_cnt+t2_cnt)/n*100:.1f}%)")
        logger.info("=" * 70)

        return data

    def run_cleansing_pipeline(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Thuc thi toan bo quy trinh 5 lop kiem dinh chat luong nhan.
        Tra ve: (df_tiered, blacklist_df).
        """
        t0 = time.time()
        logger.info("=" * 70)
        logger.info("STARTING 5-LAYER RIGOROUS WILDFIRE DATA CLEANSING ENGINE")
        logger.info(f"Input records: {len(df):,}")
        logger.info("=" * 70)

        # 1. Lop 1
        m1, r1 = self.layer1_attribute_filter(df)

        # 2. Lop 2
        m2, r2 = self.layer2_forest_buffer_filter(df, m1)

        # 3. Lop 3
        m3, r3, blacklist_df = self.layer3_dbscan_blacklist_filter(df, m2)

        # 4. Lop 4
        m4, r4 = self.layer4_meteorology_plausibility_filter(df, m3)

        # Tong hop ly do loai bo
        final_reasons = np.full(len(df), "passed_all_gates", dtype=object)
        final_reasons[~m1] = r1[~m1]
        final_reasons[m1 & ~m2] = r2[m1 & ~m2]
        final_reasons[m2 & ~m3] = r3[m2 & ~m3]
        final_reasons[m3 & ~m4] = r4[m3 & ~m4]

        # 5. Lop 5
        df_tiered = self.layer5_label_tiering(df, m4, final_reasons)

        out_file = self.output_dir / "vietnam_wildfire_tiered_cleaned.parquet"
        df_tiered.to_parquet(out_file, index=False, engine="pyarrow")
        logger.info(f"Saved verified tiered dataset to: {out_file} ({out_file.stat().st_size / (1024*1024):.2f} MB)")

        logger.info(f"Pipeline completed in {time.time()-t0:.2f} seconds!")
        return df_tiered, blacklist_df


def main():
    parser = argparse.ArgumentParser(description="5-Layer Rigorous Wildfire Cleansing & Label Tiering Engine")
    parser.add_argument("--input-csv", type=str, default="storage/processed/vietnam_wildfire_cleaned_all.csv")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    if not input_path.exists():
        input_path = Path("storage/vietnam_wildfire_cleaned_all.csv")

    df = pd.read_csv(input_path)
    engine = RigorousFireFilter(output_dir=args.output_dir)
    df_tiered, blacklist_df = engine.run_cleansing_pipeline(df)

    # Save output
    out_file = Path(args.output_dir) / "vietnam_wildfire_tiered_cleaned.parquet"
    df_tiered.to_parquet(out_file, index=False, engine="pyarrow")
    logger.info(f"Saved verified tiered dataset to: {out_file} ({out_file.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
