"""
src/modeling/training/trainer.py
--------------------------------
[Modeling > Training: Động cơ Huấn luyện Đa Mô hình]
Điều phối toàn bộ quá trình:
1. Nạp và tiền xử lý dữ liệu train, val, test.
2. Huấn luyện đa mô hình: Logistic Regression, Random Forest, LightGBM, XGBoost, PyTorch Res-MLP.
3. Áp dụng Early Stopping trên tập Validation Set để chống quá khớp (Overfitting).
4. Đánh giá kiểm thử khách quan trên Test Set (2024-2025).
5. Lưu trữ Model Checkpoints vào `storage/checkpoints/models/`.
"""

from typing import Dict, Any, Tuple, Optional
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.core.config.settings import CHECKPOINTS_DIR, PROCESSED_DATA_DIR
from src.modeling.datasets.feature_pipeline import WildfireFeaturePipeline, FEATURE_COLUMNS
from src.modeling.architectures.baseline_models import BaselineModelBuilder
from src.modeling.architectures.tree_ensembles import TreeEnsembleBuilder
from src.modeling.architectures.deep_neural_net import WildfireResMLP
from src.modeling.evaluation.metrics_evaluator import WildfireMetricsEvaluator
from src.modeling.evaluation.feature_importance import FeatureImportanceVisualizer


MODELS_DIR = CHECKPOINTS_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class WildfireModelTrainer:
    """Điều phối huấn luyện và đối chuẩn các mô hình dự báo cháy rừng."""

    def __init__(self, checkpoints_dir: Optional[Path] = None):
        self.checkpoints_dir = checkpoints_dir or MODELS_DIR
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = WildfireFeaturePipeline()
        self.evaluator = WildfireMetricsEvaluator()
        self.imp_visualizer = FeatureImportanceVisualizer()

    def train_and_evaluate_all(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        epochs_pytorch: int = 25,
        batch_size: int = 256
    ) -> Dict[str, Any]:
        """Quy trình huấn luyện và đánh giá đối chuẩn đầy đủ."""
        print("\n" + "=" * 70)
        print("STARTING WILDFIRE MULTI-MODEL TRAINING & BENCHMARKING PIPELINE")
        print("=" * 70)

        # 1. Trích xuất đặc trưng
        print("\n[*] 1/6. Engineering meteorological and FWI physical features...")
        train_feat = self.pipeline.engineer_features(train_df)
        val_feat = self.pipeline.engineer_features(val_df)
        test_feat = self.pipeline.engineer_features(test_df)

        X_train, y_train = self.pipeline.get_feature_matrix(train_feat)
        X_val, y_val = self.pipeline.get_feature_matrix(val_feat)
        X_test, y_test = self.pipeline.get_feature_matrix(test_feat)

        print(f"    - X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"    - X_val:   {X_val.shape}, y_val:   {y_val.shape}")
        print(f"    - X_test:  {X_test.shape}, y_test:  {y_test.shape}")

        results = {}
        models_proba = {}

        # 2. Huấn luyện Baseline: Logistic Regression
        print("\n[*] 2/6. Training Baseline: Logistic Regression...")
        lr = BaselineModelBuilder.build_logistic_regression()
        lr.fit(X_train, y_train)
        lr_proba = lr.predict_proba(X_test)[:, 1]
        results["Logistic Regression"] = self.evaluator.evaluate_predictions(y_test, lr_proba)
        models_proba["Logistic Regression"] = lr_proba
        joblib.dump(lr, self.checkpoints_dir / "baseline_logistic_regression.joblib")
        print(f"    [OK] Logistic Regression -> ROC-AUC: {results['Logistic Regression']['roc_auc']:.4f}, F1: {results['Logistic Regression']['f1_score']:.4f}")

        # 3. Huấn luyện Baseline: Random Forest
        print("\n[*] 3/6. Training Baseline: Random Forest...")
        rf = BaselineModelBuilder.build_random_forest()
        rf.fit(X_train, y_train)
        rf_proba = rf.predict_proba(X_test)[:, 1]
        results["Random Forest"] = self.evaluator.evaluate_predictions(y_test, rf_proba)
        models_proba["Random Forest"] = rf_proba
        joblib.dump(rf, self.checkpoints_dir / "baseline_random_forest.joblib")
        print(f"    [OK] Random Forest -> ROC-AUC: {results['Random Forest']['roc_auc']:.4f}, F1: {results['Random Forest']['f1_score']:.4f}")

        # 4. Huấn luyện SOTA 1: LightGBM
        print("\n[*] 4/6. Training SOTA 1: LightGBM (with Validation Early Stopping)...")
        lgb_model = TreeEnsembleBuilder.build_lightgbm()
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[]
        )
        lgb_proba = lgb_model.predict_proba(X_test)[:, 1]
        results["LightGBM"] = self.evaluator.evaluate_predictions(y_test, lgb_proba)
        models_proba["LightGBM"] = lgb_proba
        joblib.dump(lgb_model, self.checkpoints_dir / "sota_lightgbm_wildfire.joblib")
        print(f"    [OK] LightGBM SOTA -> ROC-AUC: {results['LightGBM']['roc_auc']:.4f}, PR-AUC: {results['LightGBM']['pr_auc']:.4f}, F1: {results['LightGBM']['f1_score']:.4f}")

        # Vẽ Feature Importance cho LightGBM
        self.imp_visualizer.plot_feature_importance(FEATURE_COLUMNS, lgb_model.feature_importances_, model_name="LightGBM")

        # 5. Huấn luyện SOTA 2: XGBoost
        print("\n[*] 5/6. Training SOTA 2: XGBoost...")
        xgb_model = TreeEnsembleBuilder.build_xgboost()
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
        results["XGBoost"] = self.evaluator.evaluate_predictions(y_test, xgb_proba)
        models_proba["XGBoost"] = xgb_proba
        joblib.dump(xgb_model, self.checkpoints_dir / "sota_xgboost_wildfire.joblib")
        print(f"    [OK] XGBoost SOTA  -> ROC-AUC: {results['XGBoost']['roc_auc']:.4f}, PR-AUC: {results['XGBoost']['pr_auc']:.4f}, F1: {results['XGBoost']['f1_score']:.4f}")

        # 6. Huấn luyện SOTA 3: Deep PyTorch Residual-MLP
        print("\n[*] 6/6. Training Deep Learning: PyTorch Residual-MLP...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        joblib.dump(scaler, self.checkpoints_dir / "pytorch_scaler.joblib")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"    - PyTorch Device: {device}")

        train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1))
        val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))
        test_dataset = TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32).unsqueeze(1))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        resmlp = WildfireResMLP(input_dim=len(FEATURE_COLUMNS), hidden_dim=128, num_blocks=3).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(resmlp.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_pytorch)

        best_val_loss = float("inf")
        best_weights_path = self.checkpoints_dir / "sota_pytorch_resmlp.pt"

        for ep in range(epochs_pytorch):
            resmlp.train()
            train_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = resmlp(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(bx)
            scheduler.step()

            resmlp.eval()
            val_loss = 0.0
            with torch.no_grad():
                for vx, vy in val_loader:
                    vx, vy = vx.to(device), vy.to(device)
                    vout = resmlp(vx)
                    vloss = criterion(vout, vy)
                    val_loss += vloss.item() * len(vx)

            val_loss /= len(val_dataset)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(resmlp.state_dict(), best_weights_path)

        # Đánh giá PyTorch trên Test Set
        resmlp.load_state_dict(torch.load(best_weights_path, map_location=device))
        resmlp.eval()
        with torch.no_grad():
            x_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
            pyt_proba = resmlp.predict_proba(x_test_t).squeeze().cpu().numpy()

        results["PyTorch Res-MLP"] = self.evaluator.evaluate_predictions(y_test, pyt_proba)
        models_proba["PyTorch Res-MLP"] = pyt_proba
        print(f"    [OK] PyTorch Res-MLP -> ROC-AUC: {results['PyTorch Res-MLP']['roc_auc']:.4f}, F1: {results['PyTorch Res-MLP']['f1_score']:.4f}")

        # Vẽ đường cong so sánh và Confusion Matrix
        print("\n[*] Generating ROC, PR Curves and Confusion Matrices (300 DPI)...")
        self.evaluator.plot_model_comparison_curves(y_test, models_proba)
        self.evaluator.plot_confusion_matrix(y_test, (lgb_proba >= 0.5).astype(int), "LightGBM")
        self.evaluator.plot_confusion_matrix(y_test, (pyt_proba >= 0.5).astype(int), "PyTorch Res-MLP")

        # Lưu kết quả Benchmark JSON
        results_file = self.checkpoints_dir / "benchmark_evaluation_summary.json"
        results_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n[OK] Benchmark results saved at: {results_file}")

        return results
