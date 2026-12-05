"""Model 1 Core Architecture: U-Net (ResNet34) cho phân đoạn rừng 6 kênh Sentinel-2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

DEFAULT_PATCH_CHANNELS = 6  # [Red, Green, Blue, NIR, SWIR1, SWIR2]


class ForestPatchDataset(Dataset):
    """Dataset nạp cặp patch ảnh Sentinel-2 6 kênh (.npz) và mặt nạ WorldCover (0/1/255)."""

    def __init__(self, patch_paths: list[str | Path], augment: bool = False) -> None:
        self.patch_paths = [Path(p) for p in patch_paths]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with np.load(self.patch_paths[idx]) as data:
            img = data["image"].astype(np.float32)  # (6, H, W)
            mask = data["mask"].astype(np.int64)    # (H, W) {0, 1, 255}

        img = np.nan_to_num(img, nan=0.0, posinf=1.5, neginf=0.0)
        img = np.clip(img, 0.0, 1.0)

        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1].copy()
                mask = mask[:, ::-1].copy()
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :].copy()
                mask = mask[::-1, :].copy()
            k = int(np.random.randint(0, 4))
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()

        return torch.from_numpy(img), torch.from_numpy(mask)


class _LightweightFallbackUNet(nn.Module):
    """Mạng U-Net thu gọn dùng khi môi trường kiểm thử cục bộ chưa cài `segmentation_models_pytorch`."""

    def __init__(self, in_channels: int = DEFAULT_PATCH_CHANNELS, base: int = 16) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True))
        self.pool = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU(inplace=True))
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec = nn.Sequential(nn.Conv2d(base * 3, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d = self.dec(torch.cat([self.up(e2), e1], dim=1))
        return self.head(d)


def build_forest_unet(
    encoder_name: str = "resnet34",
    in_channels: int = DEFAULT_PATCH_CHANNELS,
    encoder_weights: str | None = "imagenet",
) -> tuple[nn.Module, str]:
    """Khởi tạo Model A: U-Net (ResNet34) từ `segmentation_models_pytorch` (fallback nhẹ khi offline)."""
    try:
        import segmentation_models_pytorch as smp

        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=1,
        )
        return model, f"smp_unet_{encoder_name}"
    except ImportError:
        return _LightweightFallbackUNet(in_channels=in_channels), "fallback_light_unet"


def build_forest_deeplabv3plus(
    encoder_name: str = "mit_b2",
    in_channels: int = DEFAULT_PATCH_CHANNELS,
    encoder_weights: str | None = "imagenet",
) -> tuple[nn.Module, str]:
    """Khởi tạo Model B (DeepLabV3+ / SegFormer MiT-B2) để khẳng định chéo ranh giới rừng & lọc nhiễu mây."""
    try:
        import segmentation_models_pytorch as smp

        model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=1,
        )
        return model, f"smp_deeplabv3plus_{encoder_name}"
    except Exception:
        return _LightweightFallbackUNet(in_channels=in_channels), "fallback_light_deeplab"


class MaskedDiceBCELoss(nn.Module):
    """Hàm mất mát kết hợp BCEWithLogits + Soft Dice bỏ qua pixel mây/NoData (mask == 255)."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1e-5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != 255
        if not valid.any():
            return logits.sum() * 0.0
        logits_1d = logits.squeeze(1)
        tgt_float = torch.where(valid, target.float(), torch.zeros_like(target, dtype=torch.float32))
        bce_map = self.bce(logits_1d, tgt_float)
        bce_loss = bce_map[valid].mean()

        probs = torch.sigmoid(logits_1d)[valid]
        y_true = tgt_float[valid]
        inter = (probs * y_true).sum()
        dice = (2.0 * inter + self.smooth) / (probs.sum() + y_true.sum() + self.smooth)
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * (1.0 - dice)


@torch.no_grad()
def compute_segmentation_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Tính IoU (Jaccard), Dice (F1 pixel) và Pixel Accuracy trên các pixel không bị mây che."""
    valid = target != 255
    if not valid.any():
        return {"iou": 0.0, "dice": 0.0, "pixel_acc": 0.0, "valid_pixels": 0}
    preds = (torch.sigmoid(logits.squeeze(1)) >= threshold)[valid]
    y_true = (target == 1)[valid]

    tp = float((preds & y_true).sum().item())
    fp = float((preds & (~y_true)).sum().item())
    fn = float(((~preds) & y_true).sum().item())
    tn = float(((~preds) & (~y_true)).sum().item())

    iou = tp / max(1.0, tp + fp + fn)
    dice = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    acc = (tp + tn) / max(1.0, tp + fp + fn + tn)
    return {"iou": iou, "dice": dice, "pixel_acc": acc, "valid_pixels": int(valid.sum().item())}


class ForestSegmentationInference:
    """Wrapper suy luận Model 1 từ checkpoint để tạo bản đồ che phủ rừng."""

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        threshold: float = 0.5,
        arch_name: str = "smp_unet_resnet34",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.threshold = threshold
        self.arch_name = arch_name

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path, device: str = "cpu") -> "ForestSegmentationInference":
        payload: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)
        encoder = str(payload.get("encoder_name", "resnet34"))
        in_ch = int(payload.get("in_channels", DEFAULT_PATCH_CHANNELS))
        arch = str(payload.get("arch_name", "smp_unet_resnet34"))
        if arch == "fallback_light_unet":
            model: nn.Module = _LightweightFallbackUNet(in_channels=in_ch)
        else:
            model, arch = build_forest_unet(encoder_name=encoder, in_channels=in_ch, encoder_weights=None)
        model.load_state_dict(payload["state_dict"])
        return cls(model=model, device=device, threshold=float(payload.get("threshold", 0.5)), arch_name=arch)

    @torch.no_grad()
    def predict_patch_prob(self, image_6ch: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất từng pixel là rừng `(H, W)` từ tensor `(6, H, W)`."""
        arr = np.clip(np.nan_to_num(image_6ch.astype(np.float32), nan=0.0), 0.0, 1.0)
        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        prob = torch.sigmoid(self.model(x)).squeeze(0).squeeze(0).cpu().numpy()
        return prob.astype(np.float32)

    def predict_forest_ratio(self, image_6ch: np.ndarray, scl: np.ndarray | None = None) -> float:
        """Tính tỷ lệ che phủ rừng [0, 1] trên vùng ảnh hợp lệ (bỏ mây nếu có `scl`)."""
        prob = self.predict_patch_prob(image_6ch)
        if scl is not None:
            valid = ~np.isin(scl, (0, 1, 3, 8, 9, 10))
            if valid.any():
                return float((prob[valid] >= self.threshold).mean())
        return float((prob >= self.threshold).mean())
