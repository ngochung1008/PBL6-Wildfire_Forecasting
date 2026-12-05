"""Kiểm thử đơn vị suy luận cho từng Model 1-4, Spatial Eval và Meta-Fusion (Giai đoạn 3)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml_pipeline.fusion.meta_fusion import SpatialMaskedMetaLearner
from ml_pipeline.fusion.spatial_eval import build_spatial_neighbor_map, evaluate_rigid_and_spatial
from ml_pipeline.models.forest_seg.model_unet import ForestSegmentationInference, _LightweightFallbackUNet, compute_segmentation_metrics
from ml_pipeline.models.smoke_det.smoke_detector import SmokeDetectionInference, _FallbackSmokeCNN, find_smoke_class_ids
from ml_pipeline.models.thermal_anom.thermal_detector import HybridThermalAnomalyModel, ThermalAutoencoder
from ml_pipeline.models.weather_risk.weather_features import WEATHER_CAUSAL_FEATURES, WeatherRiskInference, probs_to_logit


class TestPhase3ModelsAndFusion(unittest.TestCase):
    """Kiểm thử inference của từng mô hình và Bộ hợp nhất không gian."""

    def test_model1_unet_checkpoint_and_inference(self) -> None:
        net = _LightweightFallbackUNet(in_channels=6)
        logits = torch.tensor([[[[5.0, -5.0], [5.0, -5.0]]]])
        mask = torch.tensor([[[1, 0], [1, 255]]])
        m = compute_segmentation_metrics(logits, mask)
        self.assertEqual(m["iou"], 1.0)
        self.assertEqual(m["dice"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "m1.pt"
            torch.save({"state_dict": net.state_dict(), "arch_name": "fallback_light_unet", "in_channels": 6, "threshold": 0.5}, ckpt)
            infer = ForestSegmentationInference.from_checkpoint(ckpt)
            ratio = infer.predict_forest_ratio(np.random.rand(6, 32, 32).astype(np.float32))
            self.assertTrue(0.0 <= ratio <= 1.0)

    def test_model2_smoke_inference_and_class_mapping(self) -> None:
        self.assertEqual(find_smoke_class_ids({0: "fire", 1: "Smoke"}), {1})
        self.assertEqual(find_smoke_class_ids(["smoke", "fire"]), {0})
        cnn = _FallbackSmokeCNN()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "cls.pt"
            img_p = Path(tmp) / "test.png"
            torch.save({"state_dict": cnn.state_dict(), "arch_name": "fallback_smoke_cnn"}, ckpt)
            Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8)).save(img_p)
            infer = SmokeDetectionInference.from_artifacts(convnext_ckpt=ckpt)
            res = infer.predict_image_smoke(img_p)
            self.assertTrue(0.0 <= res["smoke_prob"] <= 1.0)

    def test_model3_hybrid_thermal_inference_and_neg_veto(self) -> None:
        rng = np.random.default_rng(7)
        bg = pd.DataFrame({
            "viirs_frp_mw": np.zeros(120),
            "viirs_hotspot_count": np.zeros(120),
            "contextual_delta_bt_k": rng.normal(0.0, 1.0, 120),
            "fire_prev_30d": np.zeros(120),
            "days_since_fire": np.full(120, 60.0),
            "vpd_mean": np.full(120, 1.1),
        })
        x = HybridThermalAnomalyModel.extract_feature_matrix(bg)
        sc = StandardScaler().fit(x)
        xs = sc.transform(x).astype(np.float32)
        iso = IsolationForest(n_estimators=20, contamination=0.05, random_state=42).fit(xs)
        ae = ThermalAutoencoder()
        model = HybridThermalAnomalyModel(sc, iso, ae, {"iso_med": 0.0, "iso_scale": 0.1, "ae_med": 0.1, "ae_scale": 0.2})

        test_df = pd.DataFrame([
            {"viirs_frp_mw": 0.0, "viirs_hotspot_count": 0, "contextual_delta_bt_k": 0.0, "is_confirmed_negative_source": False},
            {"viirs_frp_mw": 150.0, "viirs_hotspot_count": 5, "contextual_delta_bt_k": 14.0, "is_confirmed_negative_source": False},
            {"viirs_frp_mw": 150.0, "viirs_hotspot_count": 5, "contextual_delta_bt_k": 14.0, "is_confirmed_negative_source": True},
        ])
        scores = model.score_dataframe(test_df)
        self.assertGreater(scores[1], scores[0])
        self.assertEqual(float(scores[2]), 0.0)

    def test_model4_weather_risk_calibrated_inference(self) -> None:
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(80, len(WEATHER_CAUSAL_FEATURES))), columns=list(WEATHER_CAUSAL_FEATURES))
        y = (X["ffmc"] > 0.0).astype(int).to_numpy()
        lgbm = lgb.LGBMClassifier(n_estimators=10, random_state=0, verbose=-1).fit(X, y)
        platt = LogisticRegression().fit(probs_to_logit(lgbm.predict_proba(X)[:, 1]), y)
        infer = WeatherRiskInference(lgbm, None, platt, (1.0, 0.0))
        probs = infer.predict_proba(X.head(10))
        self.assertEqual(probs.shape, (10,))
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

    def test_meta_fusion_spatial_veto_and_spatial_eval(self) -> None:
        val_df = pd.DataFrame([
            {"forest_density": 0.70, "smoke_prob": 0.8, "thermal_anomaly_score": 0.9, "weather_risk_prob": 0.85, "label_clean": 1},
            {"forest_density": 0.65, "smoke_prob": 0.1, "thermal_anomaly_score": 0.2, "weather_risk_prob": 0.15, "label_clean": 0},
            {"forest_density": 0.80, "smoke_prob": 0.7, "thermal_anomaly_score": 0.8, "weather_risk_prob": 0.75, "label_clean": 1},
            {"forest_density": 0.55, "smoke_prob": 0.0, "thermal_anomaly_score": 0.1, "weather_risk_prob": 0.10, "label_clean": 0},
            {"forest_density": 0.05, "smoke_prob": 0.9, "thermal_anomaly_score": 0.9, "weather_risk_prob": 0.90, "label_clean": 0},
        ])
        meta = SpatialMaskedMetaLearner.fit_on_val_oof(val_df)
        with tempfile.TemporaryDirectory() as tmp:
            meta_p = Path(tmp) / "meta_fusion.pkl"
            meta.save(meta_p)
            meta = SpatialMaskedMetaLearner.load(meta_p)
        out = meta.predict_with_attribution(val_df)
        self.assertFalse(bool(out.iloc[4]["spatial_veto_passed"]))
        self.assertEqual(float(out.iloc[4]["fusion_wildfire_prob"]), 0.0)
        self.assertEqual(float(out.iloc[4]["attr_forest_mask"]), 1.0)
        attr_sum = out.iloc[0][["attr_forest_mask", "attr_smoke_det", "attr_thermal_anom", "attr_weather_risk"]].sum()
        self.assertAlmostEqual(float(attr_sum), 1.0, places=4)

        nmap = build_spatial_neighbor_map()
        nbr_gid = [g for g in nmap["VN_025_1200_10700"] if g != "VN_025_1200_10700"][0]
        eval_df = pd.DataFrame([
            {"grid_id": "VN_025_1200_10700", "issue_date": "2025-03-01", "label_clean": 1, "score": 0.1},
            {"grid_id": nbr_gid, "issue_date": "2025-03-01", "label_clean": 0, "score": 0.9},
        ])
        res = evaluate_rigid_and_spatial(eval_df, score_col="score", threshold=0.5, neighbor_map=nmap)
        self.assertEqual(res["rigid"]["f1_score"], 0.0)
        self.assertEqual(res["spatial_r1_30km"]["f1_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
