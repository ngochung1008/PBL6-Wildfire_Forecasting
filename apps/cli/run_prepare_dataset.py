"""
apps/cli/run_prepare_dataset.py
-------------------------------
[Apps > CLI: Tiền xử lý & Chuẩn bị Tập Dữ Liệu Huấn Luyện]
Thực thi quy trình khoa học:
1. Nạp dữ liệu viễn thám đã làm sạch (583,409 điểm).
2. Trực quan hóa dữ liệu THÔ (Trước xử lý).
3. Sinh mẫu âm không cháy (Pseudo-Absence Sampler) đạt tỷ lệ cân bằng 1:1.
4. Trích xuất đặc trưng vật lý FWI & Khí quyển ERA5.
5. Phân chia Train (2018-2022), Val (2023), Test (2024-2025).
6. Trực quan hóa dữ liệu SAU XỬ LÝ (So sánh phân bố, ma trận tương quan, tính phân tách).
"""

import sys
import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config.settings import PROCESSED_DATA_DIR
from src.modeling.datasets.negative_sampler import WildfireNegativeSampler
from src.modeling.datasets.feature_pipeline import WildfireFeaturePipeline
from src.modeling.datasets.spatio_temporal_splitter import SpatioTemporalSplitter
from src.modeling.visualization.modeling_eda import ModelingEDAVisualizer


def main():
    parser = argparse.ArgumentParser(description="Chuẩn bị dữ liệu và trực quan hóa Trước & Sau xử lý")
    parser.add_argument("--max-samples", type=int, default=50000, help="Số lượng mẫu tối đa mỗi lớp")
    parser.add_argument("--neg-ratio", type=float, default=1.0, help="Tỷ lệ mẫu âm / mẫu dương")
    args = parser.parse_args()

    eda_vis = ModelingEDAVisualizer()
    real_path = PROCESSED_DATA_DIR / "vietnam_wildfire_100pct_real_ecmwf_gfs_dataset.csv"
    cleaned_path = PROCESSED_DATA_DIR / "vietnam_wildfire_cleaned_all.csv"

    if real_path.exists():
        print(f"[*] Loading 100% REAL ECMWF/GFS dataset directly from {real_path.name}...")
        dataset_df = pd.read_csv(real_path)
        print(f"[OK] Loaded {len(dataset_df):,} real wildfire & non-fire samples with ECMWF weather.")
        
        # 1. Trích xuất đặc trưng Khí quyển & Vật lý FWI từ thời tiết thực tế
        print("\n[*] Engineering meteorological, cyclical and Canadian FWI features (100% Real Weather)...")
        pipeline = WildfireFeaturePipeline()
        feature_df = pipeline.engineer_features(dataset_df)
    else:
        if not cleaned_path.exists():
            print(f"[!] File not found: {cleaned_path}")
            print("    Please run `python apps/cli/run_crawl.py` first.")
            sys.exit(1)

        print(f"[*] Loading raw dataset from {cleaned_path.name}...")
        raw_df = pd.read_csv(cleaned_path)
        print(f"[OK] Loaded {len(raw_df):,} fire points from 2018 to 2025.")

        # 1. Trực quan hóa dữ liệu TRƯỚC khi xử lý
        print("\n[*] 1/4. Generating PRE-PROCESSING EDA charts...")
        before_fig = eda_vis.plot_before_processing(raw_df)

        # 2. Sinh mẫu âm (Pseudo-Absence Sampling)
        print("\n[*] 2/4. Generating pseudo-absence samples (Non-fire class)...")
        sampler = WildfireNegativeSampler(random_state=42)
        balanced_df = sampler.generate_balanced_dataset(raw_df, negative_ratio=args.neg_ratio, max_samples=args.max_samples)

        # 3. Trích xuất đặc trưng Khí quyển & Vật lý FWI
        print("\n[*] 3/4. Engineering meteorological, cyclical and Canadian FWI features...")
        pipeline = WildfireFeaturePipeline()
        feature_df = pipeline.engineer_features(balanced_df)

    # 4. Phân chia Train - Val - Test chống rò rỉ thời gian
    print("\n[*] 4/4. Performing zero-leakage Temporal Split (Train/Val/Test)...")
    splitter = SpatioTemporalSplitter()
    train_df, val_df, test_df = splitter.split(feature_df)
    saved_paths = splitter.save_splits(train_df, val_df, test_df)

    # 5. Trực quan hóa dữ liệu SAU XỬ LÝ
    print("\n[*] Generating POST-PROCESSING EDA charts (300 DPI)...")
    after_figs = eda_vis.plot_after_processing(train_df, val_df, test_df)

    print("\n" + "=" * 70)
    print("DATASET PREPARATION & PRE/POST EDA COMPLETED SUCCESSFULLY!")
    print(f"  - Train Set: {len(train_df):,} samples -> {saved_paths['train']}")
    print(f"  - Val Set:   {len(val_df):,} samples -> {saved_paths['val']}")
    print(f"  - Test Set:  {len(test_df):,} samples -> {saved_paths['test']}")
    print("  - EDA Figures saved at: storage/exports/modeling/")
    print("=" * 70)


if __name__ == "__main__":
    main()
