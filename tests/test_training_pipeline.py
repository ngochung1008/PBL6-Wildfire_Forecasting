"""tests/test_training_pipeline.py
---------------------------------
Unit tests toàn diện kiểm định pipeline dự báo cháy rừng nâng cấp:
- Kiến tạo nhãn `target_fire_3d` & đặc trưng nhân quả (`fire_history_7d`, `rh_min_rolling_3d_mean`)
- Chống rò rỉ nhãn (Anti-Leakage Schema Guard)
- `AsymmetricLossWithLogits`, `BinaryFocalLossWithLogits` (an toàn FP16 AMP) & `SpatioTemporalWildfireNet`
- Bộ tối ưu hóa 3 ngưỡng đa mục tiêu (`max_f1`, `safety_high_recall`, `high_specificity`)
- Khắc phục lỗi `IndexError: 2` trên `/root/modal_train.py` của Modal Container
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

from src.ai.dataset import (
    BASE_FEATURE_COLS,
    FastSpatioTemporalPanelDataset,
    build_queen_contiguity_matrices,
    build_queen_neighbor_map,
    compute_target_fire_3d,
    detect_and_validate_features,
    engineer_spatiotemporal_features,
)
from src.ai.train import (
    AsymmetricLossWithLogits,
    BinaryFocalLossWithLogits,
    ResidualTabularMLP,
    SpatioTemporalWildfireNet,
    TrainConfig,
    calibrate_multi_objective_thresholds,
    calibrate_spatial_multi_thresholds,
    compute_spatial_neighborhood_fields,
    evaluate_binary_predictions,
    evaluate_multi_thresholds,
    evaluate_spatial_tolerance_predictions,
    parse_args,
    resolve_dataloader_kwargs,
)


class TestWildfireTrainingComponents(unittest.TestCase):
    def test_anti_leakage_and_feature_engineering(self) -> None:
        # Tạo bảng 2 ô × 6 ngày = 12 dòng
        rows = []
        dates = pd.date_range("2024-03-01", periods=6).strftime("%Y-%m-%d")
        for gid_idx, gid in enumerate(["CELL_A", "CELL_B"]):
            for d_idx, dt in enumerate(dates):
                row = {"grid_id": gid, "date": dt}
                for col in BASE_FEATURE_COLS:
                    row[col] = float(20.0 + d_idx + gid_idx)
                row["lat_center"] = 14.0 + 0.25 * gid_idx
                row["lon_center"] = 108.0
                # Đặt cháy tại CELL_A vào ngày d_idx == 2
                is_fire = 1.0 if (gid == "CELL_A" and d_idx == 2) else 0.0
                row["label"] = is_fire
                row["n_pixels"] = 5.0 if is_fire else 0.0
                row["frp_max"] = 45.0 if is_fire else 0.0
                row["label_nonforest"] = 0.0
                row["label_lowconf"] = 0.0
                rows.append(row)

        df = pd.DataFrame(rows)
        feat_df = engineer_spatiotemporal_features(df)
        detected = detect_and_validate_features(feat_df)

        self.assertIn("fire_history_7d", detected)
        self.assertIn("rh_min_rolling_3d_mean", detected)
        self.assertIn("neighbor_fire_prev_3d", detected)
        self.assertIn("neighbor_rh_min_mean", detected)
        self.assertNotIn("label", detected)
        self.assertNotIn("target_fire_3d", detected)
        self.assertNotIn("n_pixels", detected)

        # Kiểm tra target_fire_3d cho CELL_A: cháy ở d=2 -> cửa sổ 3 ngày ở d=0, 1, 2 phải bằng 1.0, d=3 bằng 0.0
        cell_a = feat_df[feat_df["grid_id"] == "CELL_A"].reset_index(drop=True)
        cell_b = feat_df[feat_df["grid_id"] == "CELL_B"].reset_index(drop=True)
        self.assertEqual(cell_a.loc[0, "target_fire_3d"], 1.0)
        self.assertEqual(cell_a.loc[1, "target_fire_3d"], 1.0)
        self.assertEqual(cell_a.loc[2, "target_fire_3d"], 1.0)
        self.assertEqual(cell_a.loc[3, "target_fire_3d"], 0.0)

        # Kiểm tra tính nhân quả shift(2): tại d=2 và d=3 chưa được phép lộ n_pixels=5 của d=2; chỉ từ d=4 mới thấy!
        self.assertEqual(cell_a.loc[2, "fire_history_7d"], 0.0)
        self.assertEqual(cell_a.loc[3, "fire_history_7d"], 0.0)
        self.assertEqual(cell_a.loc[4, "fire_history_7d"], 5.0)

        # Kiểm tra Spatial Lags Queen's Contiguity giữa CELL_A (14.0, 108.0) và CELL_B (14.25, 108.0):
        # Tại d=4, CELL_B phải nhận đúng tổng điểm cháy neighbor_fire_prev_3d = 5.0 từ CELL_A (và d=2,3 bằng 0.0)
        self.assertEqual(cell_b.loc[2, "neighbor_fire_prev_3d"], 0.0)
        self.assertEqual(cell_b.loc[3, "neighbor_fire_prev_3d"], 0.0)
        self.assertEqual(cell_b.loc[4, "neighbor_fire_prev_3d"], 5.0)
        # neighbor_rh_min_mean của CELL_B ở d=0 phải bằng đúng rh_min của CELL_A ở d=0 (20.0)
        self.assertAlmostEqual(float(cell_b.loc[0, "neighbor_rh_min_mean"]), 20.0, places=5)

    def test_queen_contiguity_and_spatial_tolerance_double_penalty_fix(self) -> None:
        # Tạo lưới 3x3 ô (9 ô cách nhau 0.25 độ) + 1 ô xa biệt lập ở cách 2.0 độ
        gids, lats, lons = [], [], []
        for r in range(3):
            for c in range(3):
                gids.append(f"G_{r}_{c}")
                lats.append(15.0 + 0.25 * r)
                lons.append(107.0 + 0.25 * c)
        gids.append("G_FAR")
        lats.append(18.0)
        lons.append(109.0)

        lats_arr = np.array(lats, dtype=np.float32)
        lons_arr = np.array(lons, dtype=np.float32)
        adj_bin, _, adj_inc = build_queen_contiguity_matrices(lats_arr, lons_arr)
        nbr_map = build_queen_neighbor_map(gids, lats_arr, lons_arr)

        # Ô tâm G_1_1 (index 4) phải có đúng 8 láng giềng tiếp giáp Queen và 9 ô trong vùng r=1 cell
        self.assertEqual(len(nbr_map["G_1_1"]), 8)
        self.assertEqual(int(adj_bin[4].sum()), 8)
        self.assertEqual(int(adj_inc[4].sum()), 9)
        self.assertEqual(len(nbr_map["G_FAR"]), 0)

        # Minh họa hiệu ứng "Phạt kép" (Double Penalty):
        # Cháy thực tế tại ô tâm G_1_1 (idx=4), nhưng mô hình phát cảnh báo lệch sang láng giềng G_1_2 (idx=5)
        n_cells = 10
        y_true = np.zeros(n_cells, dtype=np.int64)
        y_true[4] = 1
        y_prob = np.full(n_cells, 0.05, dtype=np.float64)
        y_prob[5] = 0.90  # Cảnh báo ở ô láng giềng tiếp giáp (~28km)

        rigid = evaluate_binary_predictions(y_true, y_prob, threshold=0.5)
        self.assertEqual(rigid["f1_pos"], 0.0)
        self.assertEqual(rigid["confusion_matrix"]["fp"], 1)
        self.assertEqual(rigid["confusion_matrix"]["fn"], 1)

        cell_idx = np.arange(n_cells, dtype=np.int64)
        day_idx = np.zeros(n_cells, dtype=np.int64)
        yt_dil, yp_dil = compute_spatial_neighborhood_fields(
            y_true, y_prob, cell_idx, day_idx, n_cells=n_cells, adj_inclusive=adj_inc
        )
        spatial = evaluate_spatial_tolerance_predictions(
            y_true, y_prob, yt_dil, yp_dil, threshold=0.5
        )
        self.assertEqual(spatial["spatial_precision"], 1.0)
        self.assertEqual(spatial["spatial_recall"], 1.0)
        self.assertEqual(spatial["spatial_f1"], 1.0)
        self.assertEqual(spatial["spatial_pr_auc"], 1.0)
        self.assertEqual(spatial["confusion_matrix"]["fp"], 0)
        self.assertEqual(spatial["confusion_matrix"]["fn"], 0)
        self.assertEqual(spatial["confusion_matrix"]["tp"], 1)

    def test_fast_panel_dataset_window_alignment(self) -> None:
        panel = np.arange(2 * 6 * 3, dtype=np.float32).reshape(2, 6, 3)
        left_pad = np.repeat(panel[:, :1, :], repeats=2, axis=1)
        padded = torch.from_numpy(np.concatenate([left_pad, panel], axis=1))

        ds = FastSpatioTemporalPanelDataset(
            padded_panel_x=padded,
            cell_indices=np.array([0, 1]),
            day_indices=np.array([0, 4]),
            labels=np.array([0.0, 1.0], dtype=np.float32),
            seq_len=3,
        )
        xb, yb = ds.__getitems__([0, 1])
        self.assertEqual(tuple(xb.shape), (2, 3, 3))
        self.assertTrue(torch.allclose(xb[1], torch.from_numpy(panel[1, 2:5])))
        self.assertEqual(yb.tolist(), [0.0, 1.0])

    def test_losses_and_spatio_temporal_net_fp16_safety(self) -> None:
        model = SpatioTemporalWildfireNet(num_features=39, hidden_dim=32, dropout=0.1)
        x = torch.randn(8, 14, 39)
        y = torch.tensor([0, 1, 0, 0, 1, 0, 0, 0], dtype=torch.float32)

        logits = model(x)
        self.assertEqual(tuple(logits.shape), (8,))

        for loss_fn in (
            AsymmetricLossWithLogits(gamma_pos=0.5, gamma_neg=2.5, clip=0.03, pos_weight=2.5),
            BinaryFocalLossWithLogits(alpha=0.25, gamma=2.0, pos_weight=3.0),
        ):
            fp16_logits = torch.tensor(
                [-25.0, 25.0, -3.5, 2.8], dtype=torch.float16, requires_grad=True
            )
            targets = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float32)
            loss = loss_fn(fp16_logits, targets)
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(fp16_logits.grad)
            self.assertTrue(torch.all(torch.isfinite(fp16_logits.grad)))

    def test_multi_objective_threshold_calibration(self) -> None:
        rng = np.random.default_rng(42)
        y_true = np.array([0] * 920 + [1] * 80)
        y_prob = np.concatenate(
            [rng.beta(1.2, 12.0, size=920), rng.beta(5.0, 2.0, size=80)]
        )
        thresholds = calibrate_multi_objective_thresholds(
            y_true, y_prob, safety_recall_target=0.88, high_spec_target=0.96
        )
        multi = evaluate_multi_thresholds(y_true, y_prob, thresholds)

        self.assertGreaterEqual(multi["safety_high_recall"]["recall_pos"], 0.88)
        self.assertGreaterEqual(multi["high_specificity"]["specificity"], 0.95)
        self.assertGreaterEqual(multi["high_specificity"]["accuracy"], 0.94)

    def test_cli_and_modal_container_root_safety(self) -> None:
        cfg = parse_args(["--model", "all", "--target_type", "window_3d", "--epochs", "20"])
        self.assertEqual(cfg.model_type, "all")
        self.assertEqual(cfg.target_type, "window_3d")
        self.assertEqual(cfg.batch_size, 2048)

        gpu_kwargs = resolve_dataloader_kwargs(TrainConfig(), torch.device("cuda"))
        self.assertEqual(gpu_kwargs["num_workers"], 4)
        self.assertTrue(gpu_kwargs["pin_memory"])
        self.assertTrue(gpu_kwargs["persistent_workers"])

        import src.ai.modal_train as modal_train

        self.assertEqual(modal_train.app.name, "wildfire-spatiotemporal-trainer")
        # Giả lập chạy bên trong Modal Container (/root/modal_train.py, modal.is_local() == False)
        with patch("modal.is_local", return_value=False):
            resolved = modal_train._resolve_project_root()
            self.assertEqual(resolved, Path("/root/project"))


if __name__ == "__main__":
    unittest.main()
