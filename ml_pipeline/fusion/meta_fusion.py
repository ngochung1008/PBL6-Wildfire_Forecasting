"""Bộ Hợp Nhất Đa Mô Hình (Logit-Residual Spatial-Masked Meta-Learner + Model Attribution)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from xgboost import XGBClassifier

from ml_pipeline.core.schemas.multimodal_schema import build_fusion_interaction_features

# Chỉ số đóng góp các cột trong ma trận meta 9 chiều (`_build_logit_meta_matrix`)
_MODALITY_MAP: dict[str, tuple[tuple[int, float], ...]] = {
    "weather_risk": ((0, 1.0), (5, 0.5), (6, 0.5), (8, 0.5)),
    "thermal_anom": ((1, 1.0), (4, 1.0), (5, 0.5), (7, 0.5)),
    "forest_mask": ((2, 1.0), (6, 0.5), (7, 0.5)),
    "smoke_det": ((3, 1.0), (8, 0.5)),
}


def _build_logit_meta_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Chuyển xác suất/điểm các mô hình sang không gian Log-Odds (logit) + số hạng tương tác."""
    out = build_fusion_interaction_features(df)
    w = np.clip(out["weather_risk_prob"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
    t = np.clip(out["thermal_anomaly_score"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
    f = out["forest_density"].to_numpy(dtype=np.float64)
    s = np.clip(out["smoke_prob"].to_numpy(dtype=np.float64), 0.0, 1.0)
    lw = logit(w)
    lt = logit(t)
    X = np.column_stack([
        lw, lt, f - 0.70, s, t - 0.35,
        w * (t - 0.35), (f - 0.70) * w, (f - 0.70) * (t - 0.35), s * w,
    ])
    return X, lw, out


def _make_xgb_residual() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=50, max_depth=2, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=250,
        reg_lambda=25.0, eval_metric="logloss", random_state=42, n_jobs=4,
    )


def _select_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_th, best_f1 = 0.21, -1.0
    for th in np.linspace(0.05, 0.85, 161):
        _, _, f1, _ = precision_recall_fscore_support(y_true, (probs >= th).astype(int), average="binary", zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)
    return round(best_th, 3)


class SpatialMaskedMetaLearner:
    """Bộ hợp nhất 4 mô hình AI kèm luật phủ quyết không gian (`Forest Mask >= 0.20`)."""

    def __init__(
        self,
        meta_clf: LogisticRegression,
        xgb_clf: XGBClassifier | None = None,
        ref_center: np.ndarray | None = None,
        lr_weight: float = 0.85,
        forest_veto_threshold: float = 0.20,
        optimal_threshold: float = 0.21,
        smoke_prior_boost: float = 0.35,
    ) -> None:
        self.meta_clf = meta_clf
        self.xgb_clf = xgb_clf
        self.ref_center = ref_center if ref_center is not None else np.zeros(9, dtype=np.float64)
        self.lr_weight = float(lr_weight)
        self.forest_veto_threshold = float(forest_veto_threshold)
        self.optimal_threshold = float(optimal_threshold)
        self.smoke_prior_boost = float(smoke_prior_boost)

    @classmethod
    def fit_on_val_oof(
        cls,
        val_df: pd.DataFrame,
        label_col: str = "label_clean",
        forest_veto_threshold: float = 0.20,
    ) -> "SpatialMaskedMetaLearner":
        """Huấn luyện Meta-Learner theo OOF CV theo thời gian CHỈ trên Val 2024 (không chạm Test 2025)."""
        X, lw, feat_df = _build_logit_meta_matrix(val_df)
        mask = feat_df[label_col].notna().to_numpy() & (feat_df["forest_density"].to_numpy() >= forest_veto_threshold)
        if not mask.any():
            raise ValueError("Không có mẫu rừng hợp lệ trong tập validation để huấn luyện Meta-Learner.")

        y_all = feat_df[label_col].fillna(0).astype(int).to_numpy()
        ref_center = X[mask].mean(axis=0)
        has_cv = (
            "issue_date" in feat_df.columns
            and int(mask.sum()) >= 200
            and len(pd.unique(feat_df["issue_date"])) >= 5
            and int(y_all[mask].sum()) >= 20
        )

        if has_cv:
            dates = pd.to_datetime(feat_df["issue_date"]).sort_values().unique()
            date_fold = {d: int(i * 5 // len(dates)) for i, d in enumerate(dates)}
            fold_ids = pd.to_datetime(feat_df["issue_date"]).map(date_fold).to_numpy()
            oof_lr = np.zeros(len(feat_df), dtype=np.float64)
            oof_xgb = np.zeros(len(feat_df), dtype=np.float64)
            for fd in range(5):
                tr = mask & (fold_ids != fd)
                va = mask & (fold_ids == fd)
                lr_f = LogisticRegression(C=0.2, max_iter=500, random_state=42).fit(X[tr], y_all[tr])
                xgb_f = _make_xgb_residual().fit(X[tr], y_all[tr], base_margin=lw[tr])
                oof_lr[va] = lr_f.predict_proba(X[va])[:, 1]
                oof_xgb[va] = xgb_f.predict_proba(X[va], base_margin=lw[va])[:, 1]
            oof_probs = np.where(mask, 0.85 * oof_lr + 0.15 * oof_xgb, 0.0)
            lr_weight = 0.85
            meta_clf = LogisticRegression(C=0.2, max_iter=500, random_state=42).fit(X[mask], y_all[mask])
            xgb_clf: XGBClassifier | None = _make_xgb_residual().fit(X[mask], y_all[mask], base_margin=lw[mask])
            best_th = _select_best_f1_threshold(y_all, oof_probs)
        else:
            lr_weight = 1.0
            meta_clf = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(X[mask], y_all[mask])
            xgb_clf = None
            tmp = cls(meta_clf=meta_clf, xgb_clf=None, ref_center=ref_center, lr_weight=1.0, forest_veto_threshold=forest_veto_threshold)
            p_val = tmp.predict_with_attribution(feat_df)["fusion_wildfire_prob"].to_numpy()
            best_th = _select_best_f1_threshold(y_all, p_val)

        return cls(
            meta_clf=meta_clf, xgb_clf=xgb_clf, ref_center=ref_center,
            lr_weight=lr_weight, forest_veto_threshold=forest_veto_threshold, optimal_threshold=best_th,
        )

    def predict_with_attribution(self, df: pd.DataFrame) -> pd.DataFrame:
        """Xuất xác suất cháy rừng hợp nhất, cờ phủ quyết không gian và phân tách đóng góp 4 mô hình."""
        if df.empty:
            return df.copy()

        X, lw, out = _build_logit_meta_matrix(df)
        coefs = self.meta_clf.coef_[0].astype(np.float64)
        intercept = float(self.meta_clf.intercept_[0])
        smoke_extra = self.smoke_prior_boost * np.clip(out["smoke_prob"].to_numpy(dtype=np.float64) - 0.20, 0.0, 1.0)
        p_lr = expit(np.clip(X @ coefs + intercept + smoke_extra, -30.0, 30.0))

        if self.xgb_clf is not None:
            p_xgb = self.xgb_clf.predict_proba(X, base_margin=lw)[:, 1].astype(np.float64)
            probs = self.lr_weight * p_lr + (1.0 - self.lr_weight) * p_xgb
        else:
            probs = p_lr

        # Bước 1: Luật phủ quyết không gian từ Model 1 Forest Mask (< 0.20 => loại bỏ)
        eligible = out["forest_density"].to_numpy(dtype=np.float32) >= self.forest_veto_threshold
        probs = np.where(eligible, probs, 0.0).astype(np.float32)

        # Phân tách đóng góp từng mô hình chuẩn hóa tổng = 1 trên mỗi ô hợp lệ
        term_contribs = (X - self.ref_center[None, :]) * coefs[None, :]
        raw_attr: dict[str, np.ndarray] = {}
        for mod_name, pairs in _MODALITY_MAP.items():
            raw_attr[mod_name] = sum(w * np.abs(term_contribs[:, idx]) for idx, w in pairs)
        raw_attr["smoke_det"] = raw_attr["smoke_det"] + np.abs(smoke_extra)
        raw_attr["weather_risk"] = raw_attr["weather_risk"] + 1e-4  # Bảo đảm mẫu > 0 ổn định

        attr_stack = np.column_stack([raw_attr["forest_mask"], raw_attr["smoke_det"], raw_attr["thermal_anom"], raw_attr["weather_risk"]])
        attr_norm = np.where(eligible[:, None], attr_stack / attr_stack.sum(axis=1, keepdims=True), 0.0).astype(np.float32)
        attr_norm[~eligible, 0] = 1.0

        out["spatial_veto_passed"] = eligible
        out["fusion_wildfire_prob"] = probs
        out["attr_forest_mask"] = attr_norm[:, 0]
        out["attr_smoke_det"] = attr_norm[:, 1]
        out["attr_thermal_anom"] = attr_norm[:, 2]
        out["attr_weather_risk"] = attr_norm[:, 3]
        return out

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            pickle.dump({
                "meta_clf": self.meta_clf,
                "xgb_clf": self.xgb_clf,
                "ref_center": self.ref_center,
                "lr_weight": self.lr_weight,
                "forest_veto_threshold": self.forest_veto_threshold,
                "optimal_threshold": self.optimal_threshold,
                "smoke_prior_boost": self.smoke_prior_boost,
            }, f)

    @classmethod
    def load(cls, path: Path) -> "SpatialMaskedMetaLearner":
        with open(path, "rb") as f:
            pkg: dict[str, Any] = pickle.load(f)
        meta_clf = pkg.get("meta_clf")
        if meta_clf is not None and not hasattr(meta_clf, "multi_class"):
            meta_clf.multi_class = "auto"
        return cls(**pkg)
