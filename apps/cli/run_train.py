"""
apps/cli/run_train.py
---------------------
[Apps > CLI: Huấn luyện & Đánh giá Đa Mô hình Cục bộ]
Tự động đọc các tập split (train, val, test), huấn luyện 5 mô hình:
1. Logistic Regression (Baseline)
2. Random Forest (Baseline)
3. LightGBM (SOTA GBDT)
4. XGBoost (SOTA GBDT)
5. PyTorch Residual-MLP (Deep Learning)
Và xuất bảng so sánh đối chuẩn khoa học (Benchmark Summary).
"""

import sys
import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config.settings import PROCESSED_DATA_DIR
from src.modeling.training.trainer import WildfireModelTrainer


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá đối chuẩn các mô hình dự báo cháy rừng")
    parser.add_argument("--epochs", type=int, default=20, help="Số epochs huấn luyện PyTorch")
    parser.add_argument("--batch-size", type=int, default=256, help="Kích thước batch size")
    args = parser.parse_args()

    split_dir = PROCESSED_DATA_DIR / "splits"
    train_path = split_dir / "train_dataset.csv"
    val_path = split_dir / "val_dataset.csv"
    test_path = split_dir / "test_dataset.csv"

    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        print("[!] Split datasets not found. Automatically running `run_prepare_dataset.py` first...")
        from apps.cli.run_prepare_dataset import main as prep_main
        prep_main()

    print("[*] Loading train, val, test datasets from disk...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    trainer = WildfireModelTrainer()
    results = trainer.train_and_evaluate_all(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        epochs_pytorch=args.epochs,
        batch_size=args.batch_size
    )

    # Print Comparative Benchmark Table
    summary_df = pd.DataFrame(results).T
    summary_df = summary_df[["roc_auc", "pr_auc", "f1_score", "f1_macro", "accuracy", "brier_score"]]
    summary_df.columns = ["ROC-AUC", "PR-AUC", "F1 (Binary)", "F1 (Macro)", "Accuracy", "Brier Score"]

    print("\n" + "=" * 80)
    print("BENCHMARK EVALUATION SUMMARY ON UNSEEN TEST SET (2024 - 2025)")
    print("=" * 80)
    print(summary_df.to_string())
    print("=" * 80)
    print("Model checkpoints saved at: storage/checkpoints/models/")
    print("ROC, PR Curves and Confusion Matrices saved at: storage/exports/modeling/")


if __name__ == "__main__":
    main()
