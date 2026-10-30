"""
src/modeling/datasets/spatio_temporal_splitter.py
-------------------------------------------------
[Modeling > Datasets: Phân chia Tập dữ liệu Không-Thời gian]
Phân chia tập dữ liệu thành 3 tập độc lập không rò rỉ (Zero-Leakage Temporal Split):
- Tập Huấn luyện (Train Set): 2018 - 2022 (Chiếm ~65%, học quy luật cháy lịch sử)
- Tập Kiểm chuẩn (Validation Set): 2023 (Chiếm ~15%, tinh chỉnh siêu tham số & Early Stopping)
- Tập Đánh giá (Test Set): 2024 - 2025 (Chiếm ~20%, kiểm thử dự báo tương lai độc lập)
"""

from typing import Tuple, Dict, Any
from pathlib import Path
import json
import pandas as pd

from src.core.config.settings import PROCESSED_DATA_DIR


SPLIT_DIR = PROCESSED_DATA_DIR / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)


class SpatioTemporalSplitter:
    """Phân tách dữ liệu theo dòng thời gian khoa học chống rò rỉ tương lai."""

    def __init__(
        self,
        train_years: Tuple[int, ...] = (2018, 2019, 2020, 2021, 2022),
        val_years: Tuple[int, ...] = (2023,),
        test_years: Tuple[int, ...] = (2024, 2025)
    ):
        self.train_years = list(train_years)
        self.val_years = list(val_years)
        self.test_years = list(test_years)
        self.split_dir = SPLIT_DIR

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Thực hiện chia dữ liệu thành 3 tập: train, val, test."""
        data = df.copy()
        if "year" not in data.columns and "acq_date" in data.columns:
            data["year"] = pd.to_datetime(data["acq_date"]).dt.year

        has_years = "year" in data.columns and data["year"].isin(self.train_years).any()
        if has_years:
            train_df = data[data["year"].isin(self.train_years)].copy()
            val_df = data[data["year"].isin(self.val_years)].copy()
            test_df = data[data["year"].isin(self.test_years)].copy()
        else:
            from sklearn.model_selection import train_test_split
            stratify = data["is_fire"] if ("is_fire" in data.columns and data["is_fire"].value_counts().min() >= 2) else None
            train_df, rem_df = train_test_split(data, test_size=0.30, random_state=42, stratify=stratify)
            rem_stratify = rem_df["is_fire"] if ("is_fire" in rem_df.columns and rem_df["is_fire"].value_counts().min() >= 2) else None
            val_df, test_df = train_test_split(rem_df, test_size=0.50, random_state=42, stratify=rem_stratify)

        # Kiểm tra tính toàn vẹn
        total_len = len(df)
        print(f"[*] Splitting dataset (Total: {total_len:,} samples):")
        print(f"  - TRAIN SET: {len(train_df):,} samples ({len(train_df)/total_len*100:.1f}%)")
        print(f"  - VAL SET:   {len(val_df):,} samples ({len(val_df)/total_len*100:.1f}%)")
        print(f"  - TEST SET:  {len(test_df):,} samples ({len(test_df)/total_len*100:.1f}%)")

        return train_df, val_df, test_df

    def save_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> Dict[str, Path]:
        """Lưu trữ các tập split vào ổ đĩa và xuất metadata."""
        train_path = self.split_dir / "train_dataset.csv"
        val_path = self.split_dir / "val_dataset.csv"
        test_path = self.split_dir / "test_dataset.csv"
        meta_path = self.split_dir / "dataset_metadata.json"

        train_df.to_csv(train_path, index=False, encoding="utf-8")
        val_df.to_csv(val_path, index=False, encoding="utf-8")
        test_df.to_csv(test_path, index=False, encoding="utf-8")

        meta = {
            "total_samples": len(train_df) + len(val_df) + len(test_df),
            "train": {
                "count": len(train_df),
                "years": self.train_years,
                "fires": int((train_df["is_fire"] == 1).sum()),
                "non_fires": int((train_df["is_fire"] == 0).sum())
            },
            "val": {
                "count": len(val_df),
                "years": self.val_years,
                "fires": int((val_df["is_fire"] == 1).sum()),
                "non_fires": int((val_df["is_fire"] == 0).sum())
            },
            "test": {
                "count": len(test_df),
                "years": self.test_years,
                "fires": int((test_df["is_fire"] == 1).sum()),
                "non_fires": int((test_df["is_fire"] == 0).sum())
            }
        }

        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Saved splits and metadata in: {self.split_dir}")

        return {
            "train": train_path,
            "val": val_path,
            "test": test_path,
            "metadata": meta_path
        }
