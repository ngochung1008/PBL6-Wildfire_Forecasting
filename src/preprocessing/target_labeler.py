"""
src/preprocessing/target_labeler.py
-----------------------------------
[Preprocessing: Module Xu Ly Nhan Muc Tieu (Ground Truth Target Generator)]

Khai thac du lieu diem chay ve tinh NASA FIRMS VIIRS/MODIS (2018 - 2025):
1. Loc diem nhiet tin cay (confidence: nominal/high cho VIIRS, >=50 cho MODIS).
2. Anh xa khong gian toa do diem chay vao Cell ID cua he luoi chuan 0.25 deg co rung.
3. Sinh nhan duong (Y = 1): Cac cap (grid_id, acq_date) co diem nhiet.
4. Chien luoc Hard Negative Sampling (Y = 0): Lay mau am phan tang cac o co rung
   lan can (cach 1 - 3 o luoi) trong cung ngay mua kho, dat ty le Negative:Positive = 4:1.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TargetLabeler")

# Do phan giai luoi GFS chuan
GRID_RESOLUTION = 0.25


class WildfireTargetLabeler:
    """Bo tao ma tran nhan muc tieu (Ground Truth Target Matrix) cho bai toan Wildfire Forecasting."""

    def __init__(
        self,
        grid_parquet_path: Optional[Union[str, Path]] = None,
        firms_csv_path: Optional[Union[str, Path]] = None,
    ):
        """
        Khoi tao TargetLabeler.
        """
        # Tim file luoi rung chuan 0.25 deg
        candidate_grids = [
            grid_parquet_path,
            Path("data/processed/vietnam_grid_025_forest.parquet"),
            Path("data/processed/vietnam_grid_025_forest.csv"),
        ]
        self.grid_path = next((Path(p) for p in candidate_grids if p and Path(p).exists()), None)

        # Tim file diem chay da lam sach
        candidate_firms = [
            firms_csv_path,
            Path("storage/processed/vietnam_wildfire_cleaned_all.csv"),
            Path("storage/vietnam_wildfire_cleaned_all.csv"),
        ]
        self.firms_path = next((Path(p) for p in candidate_firms if p and Path(p).exists()), None)

        self.grid_df: Optional[pd.DataFrame] = None
        self.grid_id_set: set = set()
        self.grid_coord_dict: Dict[str, Tuple[float, float]] = {}

    def load_grid(self) -> pd.DataFrame:
        """Nap danh sach cac o luoi 0.25 deg co ty le rung hop le."""
        if not self.grid_path or not self.grid_path.exists():
            raise FileNotFoundError(
                "Khong tim thay file luoi rung 0.25 deg. Vui long chay `src/preprocessing/grid_mask_builder.py` truoc."
            )

        logger.info(f"Loading standard forest grid from: {self.grid_path}")
        if self.grid_path.suffix.lower() == ".parquet":
            df = pd.read_parquet(self.grid_path)
        else:
            df = pd.read_csv(self.grid_path)

        self.grid_df = df
        self.grid_id_set = set(df["grid_id"].unique())
        self.grid_coord_dict = {
            r["grid_id"]: (r["lat_center"], r["lon_center"])
            for _, r in df.iterrows()
        }

        logger.info(f"Loaded {len(self.grid_df)} forest grid cells (Grid ID set size: {len(self.grid_id_set)}).")
        return self.grid_df

    def load_clean_firms(
        self,
        start_year: int = 2018,
        end_year: int = 2025,
        min_modis_confidence: int = 50,
    ) -> pd.DataFrame:
        """
        Doc va loc diem chay tin cay tu kho NASA FIRMS da tien xu ly.

        Args:
            start_year: Nam bat dau lay mau (>= 2018).
            end_year: Nam ket thuc lay mau.
            min_modis_confidence: Nguong tin cay toi thieu cho MODIS (0 - 100).
        """
        if not self.firms_path or not self.firms_path.exists():
            raise FileNotFoundError(f"Khong tim thay file diem chay: {self.firms_path}")

        logger.info(f"Loading NASA FIRMS active fire hotspots from: {self.firms_path}")
        # Doc cac cot can thiet de toi uu RAM
        cols_needed = [
            "latitude", "longitude", "acq_date", "confidence", "frp",
            "brightness_temp", "sensor", "year", "type"
        ]
        try:
            df = pd.read_csv(self.firms_path, usecols=lambda c: c in cols_needed)
        except Exception:
            df = pd.read_csv(self.firms_path)

        logger.info(f"Raw fire records read: {len(df):,}")

        # 1. Loc theo nam
        if "year" in df.columns:
            df = df[(df["year"] >= start_year) & (df["year"] <= end_year)].copy()
        elif "acq_date" in df.columns:
            df["year"] = pd.to_datetime(df["acq_date"]).dt.year
            df = df[(df["year"] >= start_year) & (df["year"] <= end_year)].copy()

        logger.info(f"Filtered years {start_year} - {end_year}: {len(df):,} records remaining.")

        # 2. Loc loai diem chay (Loai bo chay cong nghiep / gas flare)
        if "type" in df.columns:
            # 0: presumed vegetation fire, 1: active volcano
            df = df[df["type"].isin([0, 1])].copy()

        # 3. Loc do tin cay (Confidence Filter)
        sensor_str = df["sensor"].astype(str).str.lower()
        is_viirs = sensor_str.str.contains("viirs")
        is_modis = sensor_str.str.contains("modis")

        conf_str = df["confidence"].astype(str).str.lower().str.strip()
        viirs_valid = is_viirs & conf_str.isin(["n", "nominal", "h", "high"])

        modis_conf = pd.to_numeric(df["confidence"], errors="coerce").fillna(0)
        modis_valid = is_modis & (modis_conf >= min_modis_confidence)

        # Giu lai cac diem thoa man 1 trong 2 cam bien
        df_valid = df[viirs_valid | modis_valid].copy()
        logger.info(f"Filtered confident fire hotspots: {len(df_valid):,} records ({len(df_valid)/len(df)*100:.1f}% retain rate).")

        return df_valid

    def map_hotspots_to_grid(self, df_hotspots: pd.DataFrame) -> pd.DataFrame:
        """
        Anh xa toa do diem chay vao he luoi 0.25 deg va loc o co ty le rung hop le.
        Su dung phep toan vector hoa tinh toa do tam cach deu 0.25 deg.
        """
        if self.grid_df is None:
            self.load_grid()

        df = df_hotspots.copy()

        # Tinh toa do tam o 0.25 deg gan nhat
        lat_c = np.round(df["latitude"].values / GRID_RESOLUTION) * GRID_RESOLUTION
        lon_c = np.round(df["longitude"].values / GRID_RESOLUTION) * GRID_RESOLUTION

        # Dinh danh grid_id dong bo
        lat_code = np.round(lat_c * 100).astype(int)
        lon_code = np.round(lon_c * 100).astype(int)
        df["grid_id"] = "VN_025_" + lat_code.astype(str) + "_" + lon_code.astype(str)

        # Loc chi giu cac diem chay nam trong 460 o luoi co rung
        initial_count = len(df)
        df_forest_fire = df[df["grid_id"].isin(self.grid_id_set)].copy()
        logger.info(
            f"Mapped hotspots to forest grid cells: {initial_count:,} -> {len(df_forest_fire):,} points "
            f"located inside forest grid cells ({len(df_forest_fire)/initial_count*100:.1f}% inside forest)."
        )

        return df_forest_fire

    def generate_positive_samples(self, df_forest_fire: pd.DataFrame) -> pd.DataFrame:
        """
        Tong hop diem chay thanh cac cap (grid_id, acq_date) duong (Y = 1).
        """
        logger.info("Aggregating fire events into positive (grid_id, acq_date) target pairs (Y=1)...")

        # Chuan hoa chuoi ngay
        df_forest_fire["acq_date"] = pd.to_datetime(df_forest_fire["acq_date"]).dt.strftime("%Y-%m-%d")

        positives = (
            df_forest_fire.groupby(["grid_id", "acq_date"])
            .agg(
                fire_count=("latitude", "count"),
                max_frp=("frp", "max"),
                mean_brightness=("brightness_temp", "mean"),
            )
            .reset_index()
        )

        positives["fire_occurred"] = 1
        positives["max_frp"] = positives["max_frp"].round(2)
        positives["mean_brightness"] = positives["mean_brightness"].round(2)

        logger.info(f"Total positive target instances generated (Y=1): {len(positives):,}")
        return positives

    def sample_hard_negatives(
        self,
        positives_df: pd.DataFrame,
        dry_season_only: bool = True,
        negative_ratio: float = 4.0,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Chien luoc lay mau am phan tang Spatio-temporal Hard Negatives (Y = 0):
        1. Uu tien chon cac o luoi co rung lan can dam chay (khoang cach 1 den 3 o luoi) trong cung ngay.
        2. Tap trung vao mua kho (Thang 12 den Thang 5 nam sau).
        3. Can bang ty le Negative : Positive = 4:1.
        """
        logger.info(f"Starting Spatio-Temporal Hard Negative Sampling (ratio={negative_ratio}:1, dry_season={dry_season_only})...")
        rng = np.random.default_rng(random_state)

        all_grid_ids = list(self.grid_id_set)
        all_dates = sorted(positives_df["acq_date"].unique())

        # Neu chi lay mua kho (Thang 12, 1, 2, 3, 4, 5)
        if dry_season_only:
            dry_months = {12, 1, 2, 3, 4, 5}
            target_dates = [d for d in all_dates if pd.to_datetime(d).month in dry_months]
            logger.info(f"Filtered dry season dates (Dec-May): {len(all_dates)} -> {len(target_dates)} dates.")
        else:
            target_dates = all_dates

        # Index cac o duong theo ngay
        pos_by_date = positives_df.groupby("acq_date")["grid_id"].apply(set).to_dict()

        # Toa do cac o luoi de tinh khoang cach
        coords = np.array([self.grid_coord_dict[gid] for gid in all_grid_ids])  # shape (N, 2): lat, lon
        grid_id_to_idx = {gid: i for i, gid in enumerate(all_grid_ids)}

        negative_rows = []

        for date_str in target_dates:
            pos_grids_today = pos_by_date.get(date_str, set())
            n_pos = len(pos_grids_today)
            if n_pos == 0:
                # Ngay khong co chay nao trong mua kho: lay mau ngau nhien 5 o dai dien
                n_neg_target = 5
            else:
                n_neg_target = int(np.ceil(n_pos * negative_ratio))

            # Tap hop cac o rung KHONG bi chay trong ngay nay
            non_fire_candidates = [gid for gid in all_grid_ids if gid not in pos_grids_today]
            if not non_fire_candidates:
                continue

            hard_negatives = []
            if n_pos > 0:
                # Tim cac o cach cac o co chay tu 1 den 3 o luoi (~25km den 75km)
                pos_indices = [grid_id_to_idx[gid] for gid in pos_grids_today if gid in grid_id_to_idx]
                pos_coords = coords[pos_indices]  # (K, 2)

                cand_indices = [grid_id_to_idx[gid] for gid in non_fire_candidates]
                cand_coords = coords[cand_indices]  # (M, 2)

                # Khoang cach theo don vi buoc luoi: max(|dlat|, |dlon|) / 0.25
                dlat = np.abs(cand_coords[:, 0, None] - pos_coords[:, 0]) / GRID_RESOLUTION
                dlon = np.abs(cand_coords[:, 1, None] - pos_coords[:, 1]) / GRID_RESOLUTION
                grid_dist = np.maximum(dlat, dlon)  # (M, K)
                min_dist_to_fire = np.min(grid_dist, axis=1)  # (M,)

                # Hard negatives: 1.0 <= min_dist <= 3.0
                hard_mask = (min_dist_to_fire >= 1.0) & (min_dist_to_fire <= 3.0)
                hard_indices = np.where(hard_mask)[0]
                hard_negatives = [non_fire_candidates[i] for i in hard_indices]

            # Chon mau: Uu tien Hard Negatives truoc, neu thieu thi bu bang non_fire_candidates
            selected_negatives = []
            if len(hard_negatives) >= n_neg_target:
                chosen = rng.choice(hard_negatives, size=n_neg_target, replace=False)
                selected_negatives.extend(chosen)
            else:
                selected_negatives.extend(hard_negatives)
                remaining_needed = n_neg_target - len(hard_negatives)
                other_candidates = [g for g in non_fire_candidates if g not in set(hard_negatives)]
                if other_candidates:
                    n_more = min(remaining_needed, len(other_candidates))
                    chosen_more = rng.choice(other_candidates, size=n_more, replace=False)
                    selected_negatives.extend(chosen_more)

            for gid in selected_negatives:
                negative_rows.append({
                    "grid_id": gid,
                    "acq_date": date_str,
                    "fire_count": 0,
                    "max_frp": 0.0,
                    "mean_brightness": 0.0,
                    "fire_occurred": 0,
                })

        negatives_df = pd.DataFrame(negative_rows)
        logger.info(f"Total hard negative instances generated (Y=0): {len(negatives_df):,}")
        return negatives_df

    def create_target_matrix(
        self,
        start_year: int = 2018,
        end_year: int = 2025,
        dry_season_only: bool = True,
        negative_ratio: float = 4.0,
        sample_limit: Optional[int] = None,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Quy trinh toan dien tao ma tran nhan muc tieu (Y=1 va Y=0).
        """
        # 1. Nap luoi rung
        self.load_grid()

        # 2. Nap va loc diem chay
        hotspots = self.load_clean_firms(start_year=start_year, end_year=end_year)

        # 3. Anh xa diem chay vao o luoi co rung
        forest_fires = self.map_hotspots_to_grid(hotspots)

        # 4. Tao nhan duong Y=1
        positives = self.generate_positive_samples(forest_fires)

        # Neu can lay thu nghiem N mau (sample_limit)
        if sample_limit and sample_limit > 0:
            logger.info(f"Thuc hien chay thu nghiem voi gioi han sample_limit = {sample_limit} mau...")
            positives = positives.head(sample_limit).copy()

        # 5. Lay mau am Hard Negatives Y=0
        negatives = self.sample_hard_negatives(
            positives_df=positives,
            dry_season_only=dry_season_only,
            negative_ratio=negative_ratio,
            random_state=random_state,
        )

        # 6. Ghep noi nhan duong va nhan am
        combined = pd.concat([positives, negatives], ignore_index=True)

        # 7. Merge thong tin thuoc tinh tinh cua o luoi
        grid_info_cols = ["grid_id", "lat_center", "lon_center", "min_lat", "max_lat", "min_lon", "max_lon", "province", "forest_ratio", "forest_ratio_land"]
        target_matrix = combined.merge(self.grid_df[grid_info_cols], on="grid_id", how="left")

        # 8. Sap xep va dinh dang thoi gian
        target_matrix["acq_date"] = pd.to_datetime(target_matrix["acq_date"])
        target_matrix = target_matrix.sort_values(by=["acq_date", "grid_id"]).reset_index(drop=True)
        target_matrix["date"] = target_matrix["acq_date"].dt.strftime("%Y-%m-%d")

        logger.info(f"Target matrix assembled successfully! Total rows: {len(target_matrix):,}")
        logger.info(f"Label distribution:\n{target_matrix['fire_occurred'].value_counts(normalize=True).to_dict()}")

        return target_matrix

    def save_target_matrix(
        self,
        df: pd.DataFrame,
        output_dir: Union[str, Path] = "data/processed",
        base_name: str = "vietnam_wildfire_target_labels",
    ) -> Dict[str, Path]:
        """Luu ket qua ma tran nhan ra Parquet va CSV."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        paths = {}
        # 1. Parquet
        p_path = out_dir / f"{base_name}.parquet"
        df.to_parquet(p_path, index=False, engine="pyarrow", compression="snappy")
        paths["parquet"] = p_path
        logger.info(f"Saved Parquet: {p_path} ({p_path.stat().st_size / 1024:.1f} KB)")

        # 2. CSV
        c_path = out_dir / f"{base_name}.csv"
        df.to_csv(c_path, index=False)
        paths["csv"] = c_path
        logger.info(f"Saved CSV: {c_path} ({c_path.stat().st_size / 1024:.1f} KB)")

        return paths


def main():
    parser = argparse.ArgumentParser(
        description="NASA FIRMS 0.25deg Ground Truth Target Generator with Hard Negative Sampling"
    )
    parser.add_argument("--start-year", type=int, default=2018, help="Start year of FIRMS observations")
    parser.add_argument("--end-year", type=int, default=2025, help="End year of FIRMS observations")
    parser.add_argument("--neg-ratio", type=float, default=4.0, help="Negative-to-Positive ratio (e.g. 4.0 for 4:1)")
    parser.add_argument("--all-seasons", action="store_true", help="Include wet season (Default: dry season Dec-May only)")
    parser.add_argument("--sample-limit", type=int, default=None, help="Limit number of positive samples for quick PoC test (e.g. 100)")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--base-name", type=str, default="vietnam_wildfire_target_labels", help="Base filename")

    args = parser.parse_args()

    labeler = WildfireTargetLabeler()
    target_df = labeler.create_target_matrix(
        start_year=args.start_year,
        end_year=args.end_year,
        dry_season_only=not args.all_seasons,
        negative_ratio=args.neg_ratio,
        sample_limit=args.sample_limit,
    )

    paths = labeler.save_target_matrix(
        df=target_df,
        output_dir=args.output_dir,
        base_name=args.base_name,
    )

    print("\n" + "=" * 75)
    print("GROUND TRUTH TARGET MATRIX GENERATED SUCCESSFULLY!")
    print(f"Total labeled records: {len(target_df):,}")
    print(f"Fire occurred (Y=1):   {int((target_df['fire_occurred'] == 1).sum()):,}")
    print(f"Non-fire (Y=0):        {int((target_df['fire_occurred'] == 0).sum()):,}")
    print(f"Parquet file saved:    {paths['parquet']}")
    print(f"CSV file saved:        {paths['csv']}")
    print("=" * 75)


if __name__ == "__main__":
    main()
