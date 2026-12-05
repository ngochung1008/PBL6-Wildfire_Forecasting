"""Model 3 Core Architecture: Isolation Forest + Deep Autoencoder phát hiện dị thường nhiệt."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

THERMAL_FEATURE_COLS: tuple[str, ...] = (
    "log1p_frp_mw",
    "cluster_pixel_count",
    "frp_rolling_3d_max",
    "contextual_delta_bt_k",
    "fire_prev_30d",
    "log1p_days_since_fire",
    "vpd_mean",
)


class ThermalAutoencoder(nn.Module):
    """Deep Autoencoder đối xứng học phân phối nền nhiệt bề mặt bình thường."""

    def __init__(self, in_dim: int = len(THERMAL_FEATURE_COLS)) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, 8),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class HybridThermalAnomalyModel:
    """Kết hợp Isolation Forest + Deep Autoencoder thành điểm dị thường nhiệt `[0, 1]`."""

    def __init__(
        self,
        scaler: StandardScaler,
        iso_forest: IsolationForest,
        autoencoder: ThermalAutoencoder,
        calibration: dict[str, float],
        device: str = "cpu",
    ) -> None:
        self.scaler = scaler
        self.iso_forest = iso_forest
        self.device = torch.device(device)
        self.autoencoder = autoencoder.to(self.device).eval()
        self.calibration = calibration

    @staticmethod
    def extract_feature_matrix(df: pd.DataFrame) -> np.ndarray:
        """Chuẩn hóa vector đầu vào đồng nhất cho cả dữ liệu lịch sử ngày và 10 phút."""
        n = len(df)
        frp_col = "viirs_frp_mw" if "viirs_frp_mw" in df.columns else ("frp_today_mw" if "frp_today_mw" in df.columns else None)
        px_col = "viirs_hotspot_count" if "viirs_hotspot_count" in df.columns else ("px_today" if "px_today" in df.columns else None)

        frp_vals = pd.to_numeric(df[frp_col], errors="coerce").fillna(0.0).to_numpy() if frp_col else np.zeros(n)
        px_vals = pd.to_numeric(df[px_col], errors="coerce").fillna(0.0).to_numpy() if px_col else np.zeros(n)
        frp_3d = pd.to_numeric(df["frp_rolling_3d_max"], errors="coerce").fillna(0.0).to_numpy() if "frp_rolling_3d_max" in df.columns else frp_vals
        cdbt = pd.to_numeric(df["contextual_delta_bt_k"], errors="coerce").fillna(0.0).to_numpy() if "contextual_delta_bt_k" in df.columns else np.zeros(n)
        prev30 = pd.to_numeric(df["fire_prev_30d"], errors="coerce").fillna(0.0).to_numpy() if "fire_prev_30d" in df.columns else np.zeros(n)
        dsf = pd.to_numeric(df["days_since_fire"], errors="coerce").fillna(90.0).clip(lower=0.0).to_numpy() if "days_since_fire" in df.columns else np.full(n, 90.0)
        vpd = pd.to_numeric(df["vpd_mean"], errors="coerce").fillna(1.0).to_numpy() if "vpd_mean" in df.columns else np.ones(n)

        mat = np.column_stack(
            [
                np.log1p(np.clip(frp_vals, 0.0, None)),
                np.clip(px_vals, 0.0, None),
                np.log1p(np.clip(frp_3d, 0.0, None)),
                np.clip(cdbt, -20.0, 60.0),
                np.clip(prev30, 0.0, None),
                np.log1p(dsf),
                np.clip(vpd, 0.0, 10.0),
            ]
        ).astype(np.float32)
        return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    def raw_anomaly_components(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Tính điểm thô từ Isolation Forest (`-decision_function`) và Autoencoder (`MSE`)."""
        x = self.extract_feature_matrix(df)
        xs = self.scaler.transform(x).astype(np.float32)
        iso_raw = -self.iso_forest.decision_function(xs)

        errs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(xs), 8192):
                xb = torch.from_numpy(xs[i : i + 8192]).to(self.device)
                recon = self.autoencoder(xb)
                mse = torch.mean((xb - recon) ** 2, dim=1).cpu().numpy()
                errs.append(mse)
        ae_raw = np.concatenate(errs, axis=0) if errs else np.zeros(0, dtype=np.float32)
        return iso_raw, ae_raw

    def score_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Tính `thermal_anomaly_score` chuẩn hóa `[0, 1]` từ 2 bộ dò dị thường."""
        if df.empty:
            return np.zeros(0, dtype=np.float32)
        iso_raw, ae_raw = self.raw_anomaly_components(df)
        z_iso = (iso_raw - self.calibration["iso_med"]) / max(1e-5, self.calibration["iso_scale"])
        z_ae = (np.log1p(np.clip(ae_raw, 0.0, None)) - self.calibration["ae_med"]) / max(
            1e-5, self.calibration["ae_scale"]
        )
        # Sigmoid chuẩn hóa tập trung ở đuôi phân phối dị thường (z > 1.5 -> score tăng mạnh)
        p_iso = 1.0 / (1.0 + np.exp(-1.35 * (z_iso - 1.25)))
        p_ae = 1.0 / (1.0 + np.exp(-1.15 * (z_ae - 1.50)))
        score = 0.55 * p_iso + 0.45 * p_ae

        if "is_confirmed_negative_source" in df.columns:
            neg = df["is_confirmed_negative_source"].fillna(False).to_numpy(dtype=bool)
            score = np.where(neg, 0.0, score)
        return np.clip(score, 0.0, 1.0).astype(np.float32)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "scaler_isoforest.pkl", "wb") as f:
            pickle.dump(
                {"scaler": self.scaler, "iso_forest": self.iso_forest, "calibration": self.calibration},
                f,
            )
        torch.save(
            {"state_dict": {k: v.cpu() for k, v in self.autoencoder.state_dict().items()}, "in_dim": len(THERMAL_FEATURE_COLS)},
            out_dir / "autoencoder.pt",
        )

    @classmethod
    def load(cls, model_dir: Path, device: str = "cpu") -> "HybridThermalAnomalyModel":
        with open(model_dir / "scaler_isoforest.pkl", "rb") as f:
            pkg = pickle.load(f)
        ae_ckpt = torch.load(model_dir / "autoencoder.pt", map_location=device, weights_only=False)
        ae = ThermalAutoencoder(in_dim=int(ae_ckpt.get("in_dim", len(THERMAL_FEATURE_COLS))))
        ae.load_state_dict(ae_ckpt["state_dict"])
        return cls(
            scaler=pkg["scaler"],
            iso_forest=pkg["iso_forest"],
            autoencoder=ae,
            calibration=pkg["calibration"],
            device=device,
        )
