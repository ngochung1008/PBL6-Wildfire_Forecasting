"""Model 2 Inference & Architecture: YOLOv8 Smoke Detector + ConvNeXt FIgLib Classifier."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from ml_pipeline.core.schemas.multimodal_schema import validate_multimodal_df
from ml_pipeline.sync.temporal_aligner import (
    assign_causal_issue_date,
    assign_vietnam_grid_id,
    load_grid_metadata,
    snap_to_10m_slot_utc,
    utc_to_ict,
)


class _FallbackSmokeCNN(nn.Module):
    """Mạng CNN nhẹ dự phòng cho kiểm thử ngoại tuyến khi không có cache trọng số `timm`."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_smoke_classifier(
    backbone: str = "convnext_tiny",
    pretrained: bool = True,
) -> tuple[nn.Module, str]:
    """Khởi tạo mô hình phân loại luồng khói nhị phân từ `timm`."""
    try:
        import timm

        model = timm.create_model(backbone, pretrained=pretrained, num_classes=1)
        return model, f"timm_{backbone}"
    except Exception:
        return _FallbackSmokeCNN(), "fallback_smoke_cnn"


def preprocess_rgb_tensor(img: Image.Image | np.ndarray, size: int = 224) -> torch.Tensor:
    """Chuẩn hóa ảnh RGB (ImageNet mean/std) cho ConvNeXt classifier."""
    if isinstance(img, np.ndarray):
        arr = img if img.dtype == np.uint8 else np.clip(img * 255.0, 0, 255).astype(np.uint8)
        pil = Image.fromarray(arr).convert("RGB")
    else:
        pil = img.convert("RGB")
    pil = pil.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(pil, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    return torch.from_numpy(np.transpose(x, (2, 0, 1)))


def find_smoke_class_ids(names_map: dict[int, str] | list[str]) -> set[int]:
    """Xác định tự động chỉ số lớp khói từ `names` của YOLOv8 (hỗ trợ cả `smoke` / `Smoke`)."""
    if isinstance(names_map, list):
        items = list(enumerate(names_map))
    else:
        items = list(names_map.items())
    smoke_ids = {int(k) for k, v in items if "smoke" in str(v).lower()}
    return smoke_ids if smoke_ids else set(int(k) for k, _ in items)


class SmokeDetectionInference:
    """Bộ suy luận hợp nhất Model 2 cho ảnh camera FIgLib và ảnh vệ tinh Himawari RGB."""

    def __init__(
        self,
        yolo_model: Any | None = None,
        cls_model: nn.Module | None = None,
        device: str = "cpu",
        conf_threshold: float = 0.12,
    ) -> None:
        self.yolo_model = yolo_model
        self.device = torch.device(device)
        self.cls_model = cls_model.to(self.device).eval() if cls_model is not None else None
        self.conf_threshold = conf_threshold
        self.smoke_class_ids = find_smoke_class_ids(getattr(yolo_model, "names", {0: "fire", 1: "smoke"}))

    @classmethod
    def from_artifacts(
        cls,
        yolo_weights: Path | None = None,
        convnext_ckpt: Path | None = None,
        device: str = "cpu",
        conf_threshold: float = 0.12,
    ) -> "SmokeDetectionInference":
        yolo_obj = None
        if yolo_weights is not None and Path(yolo_weights).is_file():
            from ultralytics import YOLO

            yolo_obj = YOLO(str(yolo_weights))

        cls_obj = None
        if convnext_ckpt is not None and Path(convnext_ckpt).is_file():
            payload = torch.load(convnext_ckpt, map_location=device, weights_only=False)
            arch = str(payload.get("arch_name", "timm_convnext_tiny"))
            backbone = arch.replace("timm_", "") if arch.startswith("timm_") else "convnext_tiny"
            if arch == "fallback_smoke_cnn":
                cls_obj = _FallbackSmokeCNN()
            else:
                cls_obj, _ = build_smoke_classifier(backbone=backbone, pretrained=False)
            cls_obj.load_state_dict(payload["state_dict"])

        return cls(yolo_model=yolo_obj, cls_model=cls_obj, device=device, conf_threshold=conf_threshold)

    @torch.no_grad()
    def predict_image_smoke(self, image_input: str | Path | np.ndarray | Image.Image) -> dict[str, Any]:
        """Dự đoán xác suất khói, số bounding box và độ tin cậy lớn nhất trên 1 ảnh."""
        smoke_boxes: list[dict[str, Any]] = []
        max_box_conf = 0.0

        if self.yolo_model is not None:
            src = str(image_input) if isinstance(image_input, Path) else image_input
            results = self.yolo_model.predict(src, conf=self.conf_threshold, verbose=False)
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for b, c, cid in zip(xyxy, confs, clss):
                    if cid in self.smoke_class_ids:
                        smoke_boxes.append({"xyxy": b.tolist(), "conf": float(c), "cls": int(cid)})
                        max_box_conf = max(max_box_conf, float(c))

        cls_prob = 0.0
        if self.cls_model is not None:
            pil_img = Image.open(image_input).convert("RGB") if isinstance(image_input, (str, Path)) else (
                Image.fromarray(image_input).convert("RGB") if isinstance(image_input, np.ndarray) else image_input
            )
            t = preprocess_rgb_tensor(pil_img).unsqueeze(0).to(self.device)
            cls_prob = float(torch.sigmoid(self.cls_model(t)).item())

        if self.yolo_model is not None and self.cls_model is not None:
            smoke_prob = float(np.clip(0.65 * max_box_conf + 0.35 * cls_prob, 0.0, 1.0))
        elif self.yolo_model is not None:
            smoke_prob = float(max_box_conf)
        else:
            smoke_prob = float(cls_prob)

        return {
            "smoke_prob": round(smoke_prob, 4),
            "smoke_box_count": len(smoke_boxes),
            "max_box_conf": round(max_box_conf, 4),
            "cls_prob": round(cls_prob, 4),
            "boxes": smoke_boxes,
        }

    def score_himawari_rgb_frame(
        self,
        rgb_png_path: Path,
        grid_lats: np.ndarray,
        grid_lons: np.ndarray,
        slot_utc: datetime | str,
        prev_smoke_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Quét cửa sổ YOLO + ConvNeXt trên ảnh Himawari-9 RGB toàn VN và gán về 460 ô lưới."""
        img = np.asarray(Image.open(rgb_png_path).convert("RGB"))
        h, w, _ = img.shape
        ts_utc = snap_to_10m_slot_utc(slot_utc)[0]
        ts_ict = utc_to_ict(pd.DatetimeIndex([ts_utc]))[0]
        issue_date = str(assign_causal_issue_date(pd.DatetimeIndex([ts_utc])).iloc[0])

        grid_probs: dict[str, tuple[float, int, float]] = {}
        tile_sz = min(256, h, w)
        stride = max(64, tile_sz // 2)
        for y0 in range(0, max(1, h - tile_sz + 1), stride):
            for x0 in range(0, max(1, w - tile_sz + 1), stride):
                y1, x1 = min(h, y0 + tile_sz), min(w, x0 + tile_sz)
                crop = img[y0:y1, x0:x1]
                if crop.mean() < 5.0:
                    continue
                pred = self.predict_image_smoke(crop)
                if pred["smoke_prob"] <= 0.0:
                    continue
                # Ánh xạ tâm bbox hoặc tâm crop về lat/lon -> grid_id
                targets = (
                    [(0.5 * (b["xyxy"][0] + b["xyxy"][2]), 0.5 * (b["xyxy"][1] + b["xyxy"][3]), b["conf"]) for b in pred["boxes"]]
                    if pred["boxes"]
                    else [(crop.shape[1] * 0.5, crop.shape[0] * 0.5, pred["smoke_prob"])]
                )
                for cx, cy, conf_val in targets:
                    gy = min(len(grid_lats) - 1, max(0, int(round(y0 + cy))))
                    gx = min(len(grid_lons) - 1, max(0, int(round(x0 + cx))))
                    gid = assign_vietnam_grid_id([grid_lats[gy]], [grid_lons[gx]])[0]
                    if gid is None:
                        continue
                    old_p, old_cnt, old_c = grid_probs.get(gid, (0.0, 0, 0.0))
                    grid_probs[gid] = (max(old_p, pred["smoke_prob"]), old_cnt + (1 if pred["boxes"] else 0), max(old_c, conf_val))

        base = load_grid_metadata()[["grid_id"]].copy()
        if prev_smoke_df is not None and not prev_smoke_df.empty:
            prev_slot = prev_smoke_df[prev_smoke_df["slot_10m_utc"] == ts_utc][["grid_id", "cloud_fraction", "quality_flag"]]
            base = base.merge(prev_slot.drop_duplicates("grid_id"), on="grid_id", how="left")
        else:
            base["cloud_fraction"] = 0.0
            base["quality_flag"] = "ok"

        base["slot_10m_utc"] = ts_utc
        base["timestamp_10m_ict"] = ts_ict
        base["issue_date"] = issue_date
        base["source"] = "himawari9_rgb"
        base["smoke_prob"] = [grid_probs.get(g, (0.0, 0, 0.0))[0] for g in base["grid_id"]]
        base["smoke_box_count"] = [grid_probs.get(g, (0.0, 0, 0.0))[1] for g in base["grid_id"]]
        base["max_box_conf"] = [grid_probs.get(g, (0.0, 0, 0.0))[2] for g in base["grid_id"]]
        base["cloud_fraction"] = base["cloud_fraction"].fillna(0.0)
        base["artifact_path"] = str(rgb_png_path)
        base["quality_flag"] = base["quality_flag"].fillna("ok")
        return validate_multimodal_df(base, "smoke_obs_10m", strict=True)
