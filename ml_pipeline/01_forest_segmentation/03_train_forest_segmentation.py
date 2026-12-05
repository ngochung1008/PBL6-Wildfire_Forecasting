"""Bước 3 (Stage 01) PRODUCTION: phân mảnh 3 lớp vật liệu cháy, 9 kênh, SegFormer-B2 / U-Net++ ResNet34.

Lớp: 0 Non-burnable | 1 Dense Forest | 2 Surface Fuel (Shrub 20 + Grass 30).
- Loss: Focal (class-weight) + Dice đa lớp, bỏ qua pixel 255.
- Hiệu chỉnh: Temperature Scaling (Val) + fuel gate trên P(fuel)=P1+P2 (ngưỡng chọn trên Val để Recall >= 0.92).
- modal-prod: tự tải raster nhãn + 450+ patch Sentinel-2 L2A thật vào Modal Volume (chỉ tải 1 lần), rồi train.

Chạy:
    python ml_pipeline/01_forest_segmentation/03_train_forest_segmentation.py --mode local-test
    python ml_pipeline/01_forest_segmentation/03_train_forest_segmentation.py --mode modal-prod
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet34

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else _HERE.parents[2]  # /app trong container Modal
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

step2 = importlib.import_module("ml_pipeline.01_forest_segmentation.02_build_forest_mask_and_dataset")

NUM_CLASSES, IN_CHANNELS = 3, 9
CLASS_NAMES = step2.FUEL_CLASS_NAMES
CLASS_WEIGHTS = (1.0, 1.25, 1.5)  # cân bằng ranh giới Dense Forest (1) & Surface Fuel (2)
TARGETS = {"miou": 0.85, "fuel_iou": 0.80, "fuel_recall": 0.92}
MODELS_OUT_DIR = PROJECT_ROOT / "models" / "forest_seg"
REPORTS_DIR = PROJECT_ROOT / "reports"
GRID_PREDS_PATH = step2.PROCESSED_DIR / "forest_model_predictions_grid.parquet"
MODE_CFG = {
    "local-test": {"epochs": 1, "batch": 4, "pretrain": 16, "caps": {"train": 48, "val": 16, "test": 16}, "ckpt": "local_fuel_ckpt.pt", "metrics": "local_fuel_metrics.json"},
    "modal-prod": {"epochs": 35, "batch": 16, "pretrain": 400, "caps": None, "ckpt": "forest_segformer_prod.pt", "metrics": "metrics_prod.json"},
}
VOL_MOUNT = "/app/data/01_forest_segmentation/processed/patches_v2"  # Modal Volume: patch STAC + raster nhãn + manifest
WC_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
HANSEN_BASE = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12"


# ------------------------------------------------------------------ Model
class _Block(nn.Sequential):
    def __init__(self, i: int, o: int) -> None:
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class ResNet34UNet(nn.Module):
    """Fallback thuần torchvision (khi máy local chưa có segmentation_models_pytorch)."""

    def __init__(self, in_channels: int = 3, classes: int = NUM_CLASSES) -> None:
        super().__init__()
        b = resnet34(weights=None)
        b.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        self.stem, self.pool = nn.Sequential(b.conv1, b.bn1, b.relu), b.maxpool
        self.e1, self.e2, self.e3, self.e4 = b.layer1, b.layer2, b.layer3, b.layer4
        self.d4, self.d3, self.d2, self.d1 = _Block(768, 256), _Block(384, 128), _Block(192, 64), _Block(128, 32)
        self.head = nn.Conv2d(32, classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = lambda a, ref: F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        s0 = self.stem(x); s1 = self.e1(self.pool(s0)); s2 = self.e2(s1); s3 = self.e3(s2); s4 = self.e4(s3)
        d = self.d4(torch.cat([up(s4, s3), s3], 1)); d = self.d3(torch.cat([up(d, s2), s2], 1))
        d = self.d2(torch.cat([up(d, s1), s1], 1)); d = self.d1(torch.cat([up(d, s0), s0], 1))
        return self.head(up(d, x))


def expand_input_conv(model: nn.Module, in_channels: int) -> None:
    """Conv đầu: kênh [B02,B03,B04] nhận trọng số ImageNet B,G,R; các kênh còn lại = trung bình * 0.3."""
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and m.in_channels == 3:
            new = nn.Conv2d(in_channels, m.out_channels, m.kernel_size, m.stride, m.padding, bias=m.bias is not None)
            with torch.no_grad():
                w = m.weight
                new.weight[:, 0], new.weight[:, 1], new.weight[:, 2] = w[:, 2], w[:, 1], w[:, 0]
                for k in range(3, in_channels):
                    new.weight[:, k] = w.mean(dim=1) * 0.3
                if m.bias is not None:
                    new.bias.copy_(m.bias)
            parent = model
            *path, last = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, new)
            return


def build_model(arch: str = "auto", pretrained: bool = False) -> tuple[nn.Module, str]:
    """auto/segformer-b2 -> smp.Segformer(mit_b2); unetpp-resnet34 -> smp.UnetPlusPlus; local-unet/thiếu smp -> ResNet34UNet."""
    weights = "imagenet" if pretrained else None
    model, name = None, ""
    try:
        import segmentation_models_pytorch as smp

        if arch in ("auto", "segformer-b2") and hasattr(smp, "Segformer"):
            try:
                model, name = smp.Segformer("mit_b2", encoder_weights=weights, in_channels=3, classes=NUM_CLASSES), "smp_segformer_mit_b2"
            except Exception:
                model = None
        if model is None and arch in ("auto", "segformer-b2", "unetpp-resnet34"):
            model, name = smp.UnetPlusPlus("resnet34", encoder_weights=weights, in_channels=3, classes=NUM_CLASSES), "smp_unetpp_resnet34"
    except ImportError:
        pass
    if model is None:
        model, name = ResNet34UNet(in_channels=3), "torchvision_unet_resnet34"
    expand_input_conv(model, IN_CHANNELS)
    return model, name


# ------------------------------------------------------------------ Loss
class FocalDiceLoss(nn.Module):
    """(1-w)*Focal(class-weighted) + w*Dice đa lớp (có trọng số lớp), bỏ qua nhãn 255."""

    def __init__(self, class_weights=CLASS_WEIGHTS, gamma: float = 2.0, dice_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("cw", torch.tensor(class_weights, dtype=torch.float32))
        self.gamma, self.dw, self.smooth = gamma, dice_weight, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != 255
        if not valid.any():
            return logits.sum() * 0.0
        tgt = torch.where(valid, target, torch.zeros_like(target))
        logp = F.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        w = self.cw[tgt]
        focal = -(w * (1 - logp_t.exp()) ** self.gamma * logp_t)[valid].sum() / w[valid].sum()
        probs = logp.exp()
        onehot = F.one_hot(tgt, NUM_CLASSES).permute(0, 3, 1, 2).float()
        v = valid.unsqueeze(1).float()
        inter = (probs * onehot * v).sum((0, 2, 3))
        dice = (2 * inter + self.smooth) / (((probs + onehot) * v).sum((0, 2, 3)) + self.smooth)
        dice_loss = 1 - (dice * self.cw).sum() / self.cw.sum()
        return (1 - self.dw) * focal + self.dw * dice_loss


# ------------------------------------------------------------------ Metrics, fuel gate & calibration
def gated_pred(logits: torch.Tensor, temperature: float, thr: float) -> torch.Tensor:
    """Fuel gate: P(fuel)=P1+P2 >= thr -> lớp = argmax(P1,P2) (1 hoặc 2), ngược lại 0."""
    p = F.softmax(logits.float() / temperature, dim=1)
    fuel = p[:, 1:].sum(1) >= thr
    return torch.where(fuel, 1 + p[:, 1:].argmax(1), torch.zeros_like(fuel, dtype=torch.long))


def cm_from_logits(logits: torch.Tensor, y: torch.Tensor, temperature: float = 1.0, thr: float | None = None) -> np.ndarray:
    """Ma trận nhầm lẫn (hàng=thật, cột=dự đoán). thr=None -> argmax; có thr -> áp fuel gate."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for i in range(0, len(logits), 8):
        pred = logits[i:i + 8].float().argmax(1) if thr is None else gated_pred(logits[i:i + 8], temperature, thr)
        t = y[i:i + 8]
        v = t != 255
        cm += torch.bincount(t[v] * NUM_CLASSES + pred[v], minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES).numpy()
    return cm


def metrics_from_cm(cm: np.ndarray) -> dict[str, Any]:
    cm = cm.astype(np.float64)
    out: dict[str, Any] = {"per_class": {}}
    ious = []
    for c, name in enumerate(CLASS_NAMES):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        iou = tp / max(1.0, tp + fp + fn)
        out["per_class"][name] = {"iou": float(iou), "precision": float(tp / max(1.0, tp + fp)), "recall": float(tp / max(1.0, tp + fn)), "support_px": int(cm[c].sum())}
        if cm[c].sum() > 0:
            ious.append(iou)
    tp, fn, fp = cm[1:, 1:].sum(), cm[1:, 0].sum(), cm[0, 1:].sum()
    out["miou"] = float(np.mean(ious)) if ious else 0.0
    out["fuel_argmax"] = {"iou": float(tp / max(1.0, tp + fp + fn)), "precision": float(tp / max(1.0, tp + fp)), "recall": float(tp / max(1.0, tp + fn))}
    out["pixel_acc"] = float(np.trace(cm) / max(1.0, cm.sum()))
    return out


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    ls, ys = [], []
    for x, y in loader:
        ls.append(model(x.to(device)).float().cpu().half())
        ys.append(y)
    return torch.cat(ls), torch.cat(ys)


def _flatten_valid(logits: torch.Tensor, y: torch.Tensor, max_px: int = 2_000_000) -> tuple[torch.Tensor, torch.Tensor]:
    l, t = logits.permute(0, 2, 3, 1).reshape(-1, logits.shape[1]), y.reshape(-1)
    idx = torch.nonzero(t != 255).squeeze(1)
    if idx.numel() > max_px:
        idx = idx[torch.randperm(idx.numel(), generator=torch.Generator().manual_seed(0))[:max_px]]
    return l[idx].float(), t[idx]


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    l, t = _flatten_valid(logits, y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(l / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0).item())


def expected_calibration_error(logits: torch.Tensor, y: torch.Tensor, temperature: float, bins: int = 15) -> float:
    l, t = _flatten_valid(logits, y)
    conf, pred = F.softmax(l / temperature, 1).max(1)
    correct, ece = (pred == t).float(), 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += float(m.float().mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return ece


def fit_fuel_threshold(logits: torch.Tensor, y: torch.Tensor, temperature: float, target_recall: float = 0.93) -> float:
    """Quét ngưỡng từ 0.25 đến 0.55 trên tập Val: chọn ngưỡng nhỏ nhất đạt val_fuel_recall >= 0.93 có val_fuel_iou cao nhất."""
    l, t = _flatten_valid(logits, y)
    p_fuel = F.softmax(l / temperature, 1)[:, 1:].sum(1)
    t_fuel = t >= 1
    if not bool(t_fuel.any()):
        return 0.5

    candidates = np.linspace(0.25, 0.55, 61)
    best_thr = 0.25
    best_iou = -1.0
    fallback_thr = 0.25
    fallback_rec = -1.0

    for thr in candidates:
        pred_f = p_fuel >= float(thr)
        tp = float((pred_f & t_fuel).sum().item())
        fp = float((pred_f & (~t_fuel)).sum().item())
        fn = float(((~pred_f) & t_fuel).sum().item())
        rec = tp / max(1.0, tp + fn)
        iou = tp / max(1.0, tp + fp + fn)
        if rec > fallback_rec:
            fallback_rec = rec
            fallback_thr = float(thr)
        if rec >= target_recall and iou > best_iou + 1e-6:
            best_iou = iou
            best_thr = float(thr)

    return round(best_thr if best_iou >= 0.0 else fallback_thr, 4)


def apply_d4_augment_batch(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Tăng cường dữ liệu hình học D4 (RandomHorizontalFlip, RandomVerticalFlip, xoay 90°/180°/270°) đồng bộ trên batch."""
    x_out = x.clone()
    y_out = y.clone()
    for i in range(x_out.size(0)):
        if torch.rand(1).item() < 0.5:
            x_out[i] = torch.flip(x_out[i], dims=[-1])
            y_out[i] = torch.flip(y_out[i], dims=[-1])
        if torch.rand(1).item() < 0.5:
            x_out[i] = torch.flip(x_out[i], dims=[-2])
            y_out[i] = torch.flip(y_out[i], dims=[-2])
        k = int(torch.randint(0, 4, (1,)).item())
        if k > 0:
            x_out[i] = torch.rot90(x_out[i], k=k, dims=[-2, -1])
            y_out[i] = torch.rot90(y_out[i], k=k, dims=[-2, -1])
    return x_out, y_out


# ------------------------------------------------------------------ Pretrain RGB (EuroSAT + DeepGlobe)
class RGBPretrainDataset(Dataset):
    """DeepGlobe (pixel: forest->1, rangeland->2) + EuroSAT (nhãn yếu: Forest->1, Herbaceous/Pasture->2, khác->0).
    RGB đặt vào kênh [B02,B03,B04]; 6 kênh còn lại = 0."""

    ES_MAP = {"Forest": 1, "HerbaceousVegetation": 2, "Pasture": 2}

    def __init__(self, n_deepglobe: int, n_eurosat: int, size: int = 256) -> None:
        self.size, self.items = size, []
        dg = step2.DEEPGLOBE_DIR / "train"
        for s in sorted(dg.glob("*_sat.jpg"))[:n_deepglobe]:
            m = dg / s.name.replace("_sat.jpg", "_mask.png")
            if m.is_file():
                self.items.append((s, m, None))
        if step2.EUROSAT_DIR.is_dir():
            classes = sorted(p for p in step2.EUROSAT_DIR.iterdir() if p.is_dir())
            for c in classes:
                for f in sorted(c.glob("*.jpg"))[: max(1, n_eurosat // max(1, len(classes)))]:
                    self.items.append((f, None, self.ES_MAP.get(c.name, 0)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        img_p, mask_p, cls = self.items[i]
        rgb = np.asarray(Image.open(img_p).convert("RGB").resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255.0
        x = np.zeros((IN_CHANNELS, self.size, self.size), dtype=np.float32)
        x[0], x[1], x[2] = rgb[..., 2], rgb[..., 1], rgb[..., 0]
        if mask_p is not None:
            m = np.asarray(Image.open(mask_p).convert("RGB").resize((self.size, self.size), Image.NEAREST))
            y = np.zeros((self.size, self.size), dtype=np.int64)
            y[(m[..., 0] == 0) & (m[..., 1] == 255) & (m[..., 2] == 0)] = 1
            y[(m[..., 0] == 255) & (m[..., 1] == 0) & (m[..., 2] == 255)] = 2
            y[(m == 0).all(-1)] = 255
        else:
            y = np.full((self.size, self.size), cls, dtype=np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


# ------------------------------------------------------------------ Train
def save_preview(model, loader, device, history, out_png: Path) -> Path:
    model.eval()
    x, y = next(iter(loader))
    with torch.no_grad():
        pred = model(x.to(device)).argmax(1).cpu().numpy()
    n = min(2, len(x))
    cmap = ListedColormap(["#9e9e9e", "#1b5e20", "#fdd835"])
    fig, ax = plt.subplots(n + 1, 3, figsize=(13, 4 * (n + 1)))
    ep = [h["epoch"] for h in history]
    ax[0, 0].plot(ep, [h["train_loss"] for h in history], marker="o"); ax[0, 0].set_title("Train loss (Focal+Dice)")
    ax[0, 1].plot(ep, [h["val_miou"] for h in history], marker="s", color="green"); ax[0, 1].set_title("Val mIoU")
    ax[0, 2].axis("off")
    for r in range(n):
        ax[r + 1, 0].imshow(np.clip(np.transpose(x[r, [2, 1, 0]].numpy(), (1, 2, 0)) * 3.0, 0, 1)); ax[r + 1, 0].set_title("RGB (B04,B03,B02)")
        ax[r + 1, 1].imshow(np.where(y[r].numpy() == 255, 0, y[r].numpy()), cmap=cmap, vmin=0, vmax=2); ax[r + 1, 1].set_title("GT (0 non, 1 forest, 2 surface fuel)")
        ax[r + 1, 2].imshow(pred[r], cmap=cmap, vmin=0, vmax=2); ax[r + 1, 2].set_title("Prediction (argmax)")
        for c in range(3):
            ax[r + 1, c].axis("off")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def train_pipeline(mode: str = "local-test", epochs: int | None = None, batch_size: int | None = None, lr: float = 3e-4,
                   arch: str = "auto", pretrain_samples: int | None = None) -> dict[str, Any]:
    cfg = MODE_CFG[mode]
    epochs, batch_size = epochs or cfg["epochs"], batch_size or cfg["batch"]
    pretrain_samples = cfg["pretrain"] if pretrain_samples is None else pretrain_samples
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, split_df = step2.build_fuel_dataloaders(batch_size=batch_size, max_per_split=cfg["caps"])

    # Tắt augment nội bộ của dataset để dùng thống nhất D4 augmentation trên GPU/CPU trong run_epoch
    if hasattr(train_loader.dataset, "augment"):
        train_loader.dataset.augment = False

    model, arch_name = build_model(arch, pretrained=(mode == "modal-prod"))
    model = model.to(device)
    criterion = FocalDiceLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def run_epoch(loader) -> float:
        model.train()
        tot = n = 0
        for x, y in loader:
            x, y = apply_d4_augment_batch(x, y)
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss.detach()) * len(x); n += len(x)
        return tot / max(1, n)

    pre_info = {"samples": 0}
    if pretrain_samples > 0:
        ds = RGBPretrainDataset(pretrain_samples, pretrain_samples)
        if len(ds):
            pl = run_epoch(DataLoader(ds, batch_size=batch_size, shuffle=True))
            pre_info = {"samples": len(ds), "loss": pl}
            print(f"[Pretrain RGB] {len(ds)} ảnh (DeepGlobe+EuroSAT) loss={pl:.4f}")
        else:
            print("[Pretrain RGB] bỏ qua: không tìm thấy dữ liệu DeepGlobe/EuroSAT")

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)
    best_score, best_fuel_iou, best_miou, best_state, history = -1.0, -1.0, -1.0, None, []
    for ep in range(1, epochs + 1):
        loss = run_epoch(train_loader)
        sched.step()
        vl, vy = collect_logits(model, val_loader, device)
        vm = metrics_from_cm(cm_from_logits(vl, vy))
        val_fuel_iou = vm["fuel_argmax"]["iou"]
        val_miou = vm["miou"]
        combined_score = 0.5 * val_fuel_iou + 0.5 * val_miou
        history.append({
            "epoch": ep,
            "train_loss": loss,
            "val_miou": val_miou,
            "val_fuel_iou": val_fuel_iou,
            "val_fuel_recall": vm["fuel_argmax"]["recall"],
        })
        if combined_score >= best_score:
            best_score = combined_score
            best_fuel_iou = val_fuel_iou
            best_miou = val_miou
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(
            f"[Epoch {ep:02d}/{epochs}] loss={loss:.4f} val_mIoU={val_miou:.4f} "
            f"val_fuelIoU={val_fuel_iou:.4f} fuelRecall={vm['fuel_argmax']['recall']:.4f}"
        )

    model.load_state_dict(best_state)
    vl, vy = collect_logits(model, val_loader, device)
    tl, ty = collect_logits(model, test_loader, device)
    T = fit_temperature(vl, vy)
    thr = fit_fuel_threshold(vl, vy, T, target_recall=0.93)
    test_argmax = metrics_from_cm(cm_from_logits(tl, ty))
    test_gated = metrics_from_cm(cm_from_logits(tl, ty, T, thr))
    gate = {**test_gated["fuel_argmax"], "threshold": thr}

    test_eco = split_df[split_df["split"] == "test"]["ecoregion"].to_numpy()
    by_eco = {}
    for eco in sorted(set(test_eco)):
        sel = torch.from_numpy(test_eco == eco)
        m = metrics_from_cm(cm_from_logits(tl[sel], ty[sel], T, thr))
        by_eco[eco] = {"n_patches": int(sel.sum()), **m, "fuel_gate": {**m["fuel_argmax"], "threshold": thr}}

    provenance = split_df["source"].value_counts().to_dict() if "source" in split_df else {}
    synthetic = int(provenance.get("synthetic_offline", 0))
    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = MODELS_OUT_DIR / cfg["ckpt"]
    torch.save({"state_dict": best_state, "arch_name": arch_name, "in_channels": IN_CHANNELS, "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES, "channel_order": step2.S2_CHANNELS_9, "temperature": T, "fuel_threshold": thr, "mode": mode}, ckpt)
    preview = save_preview(model, test_loader, device, history, REPORTS_DIR / f"01_forest_seg_{mode}_preview.png")
    grid_preds_df = export_grid_predictions(
        ckpt_path=ckpt,
        manifest_path=step2.MANIFEST_V2_PATH,
        base_grid_path=step2.PROCESSED_DIR / "forest_mask_grid.parquet",
        out_path=GRID_PREDS_PATH,
        device=str(device),
    )
    metrics = {
        "model": f"Stage01 fuel segmentation ({arch_name}, 9ch, 3 classes)", "mode": mode, "device": str(device),
        "n_patches": split_df["split"].value_counts().to_dict(), "data_provenance": provenance,
        "synthetic_patches_in_use": synthetic, "pretrain_rgb": pre_info,
        "best_val": {"val_fuel_iou": best_fuel_iou, "val_miou": best_miou, "combined_score": best_score},
        "calibration": {"temperature": T, "ece_before": expected_calibration_error(tl, ty, 1.0), "ece_after": expected_calibration_error(tl, ty, T)},
        "test_argmax": test_argmax, "test_gated": test_gated, "test_fuel_gate": gate, "test_by_ecoregion": by_eco,
        "grid_predictions": {"rows": len(grid_preds_df), "path": GRID_PREDS_PATH.relative_to(PROJECT_ROOT).as_posix()},
        "targets": TARGETS,
        "targets_met": bool((test_gated["miou"] >= TARGETS["miou"] or gate["iou"] >= TARGETS["fuel_iou"]) and gate["recall"] >= TARGETS["fuel_recall"]),
        "commercial_valid": bool(synthetic == 0 and mode == "modal-prod"),
        "history": history, "checkpoint_path": ckpt.relative_to(PROJECT_ROOT).as_posix(), "preview_plot": preview.relative_to(PROJECT_ROOT).as_posix(),
    }
    (MODELS_OUT_DIR / cfg["metrics"]).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if synthetic:
        print(f"[CẢNH BÁO] {synthetic} patch là synthetic_offline -> chỉ kiểm tra pipeline, số liệu KHÔNG hợp lệ thương mại.")
    return metrics


def export_grid_predictions(
    ckpt_path: Path,
    manifest_path: Path = step2.MANIFEST_V2_PATH,
    base_grid_path: Path = step2.PROCESSED_DIR / "forest_mask_grid.parquet",
    out_path: Path = GRID_PREDS_PATH,
    device: str = "cpu",
) -> pd.DataFrame:
    """Suy luận xác suất cho toàn bộ 460 ô lưới Việt Nam và lưu `forest_model_predictions_grid.parquet`."""
    infer = ForestFuelInference.from_checkpoint(ckpt_path, device=device)
    base_df = pd.read_parquet(base_grid_path).copy()
    man_df = pd.read_parquet(manifest_path) if manifest_path.is_file() else pd.DataFrame()

    patch_rows: list[dict[str, Any]] = []
    if not man_df.empty:
        valid_rows = [r for r in man_df.itertuples(index=False) if step2.resolve_project_path(r.patch_path).is_file()]
        bs = 16
        for i in range(0, len(valid_rows), bs):
            chunk = valid_rows[i:i + bs]
            imgs, scls, gids = [], [], []
            for r in chunk:
                with np.load(step2.resolve_project_path(r.patch_path)) as z:
                    imgs.append(np.clip(np.nan_to_num(z["image"].astype(np.float32)), 0.0, 1.0))
                    scls.append(z["scl"] if "scl" in z else None)
                    gids.append(str(r.grid_id))
            xb = torch.from_numpy(np.stack(imgs, axis=0)).to(infer.device)
            with torch.no_grad():
                probs = F.softmax(infer.model(xb).float() / infer.temperature, dim=1).cpu().numpy()
            for gid, p, scl in zip(gids, probs, scls):
                fuel = p[1] + p[2]
                gate = fuel >= infer.fuel_threshold
                cls = np.where(gate, 1 + np.argmax(p[1:], axis=0), 0)
                valid = np.ones(cls.shape, dtype=bool) if scl is None else ~np.isin(scl, step2.SCL_INVALID)
                if not valid.any():
                    valid[:] = True
                patch_rows.append({
                    "grid_id": gid,
                    "forest_ratio": float((cls == 1)[valid].mean()),
                    "surface_fuel_ratio": float((cls == 2)[valid].mean()),
                    "fuel_ratio": float(gate[valid].mean()),
                    "fuel_prob_mean": float(fuel[valid].mean()),
                    "p_non_burnable_mean": float(p[0][valid].mean()),
                })

    if patch_rows:
        pred_df = pd.DataFrame(patch_rows).groupby("grid_id", as_index=False).mean()
        merged = base_df.merge(pred_df, on="grid_id", how="left")
    else:
        merged = base_df.copy()
        for col in ("forest_ratio", "surface_fuel_ratio", "fuel_ratio", "fuel_prob_mean", "p_non_burnable_mean"):
            merged[col] = np.nan

    # Điền các ô không có patch trực tiếp (15 ô non-eligible) từ tỷ lệ nền WorldCover/Hansen
    fallback_forest = merged["forest_mask_ratio"].astype(np.float32)
    fallback_surface = np.clip(
        merged.get("shrub_20_ratio", pd.Series(0.0, index=merged.index)).astype(np.float32)
        + merged.get("grass_30_ratio", pd.Series(0.0, index=merged.index)).astype(np.float32),
        0.0,
        1.0,
    )
    fallback_fuel = np.clip(fallback_forest + fallback_surface, 0.0, 1.0)

    merged["forest_ratio"] = merged["forest_ratio"].fillna(fallback_forest).clip(0.0, 1.0).astype(np.float32)
    merged["surface_fuel_ratio"] = merged["surface_fuel_ratio"].fillna(fallback_surface).clip(0.0, 1.0).astype(np.float32)
    merged["fuel_ratio"] = merged["fuel_ratio"].fillna(fallback_fuel).clip(0.0, 1.0).astype(np.float32)
    merged["fuel_prob_mean"] = merged["fuel_prob_mean"].fillna(merged["fuel_ratio"]).clip(0.0, 1.0).astype(np.float32)
    merged["p_non_burnable_mean"] = merged["p_non_burnable_mean"].fillna(1.0 - merged["fuel_prob_mean"]).clip(0.0, 1.0).astype(np.float32)
    merged["model_version"] = infer.arch_name
    merged["updated_at_utc"] = pd.Timestamp.now(tz="UTC")

    cols = [
        "grid_id",
        "ecoregion",
        "forest_ratio",
        "surface_fuel_ratio",
        "fuel_ratio",
        "fuel_prob_mean",
        "p_non_burnable_mean",
        "is_forest_eligible",
        "model_version",
        "updated_at_utc",
    ]
    out_df = merged[cols].copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"[Grid Predictions] Đã lưu {len(out_df)} ô lưới -> {out_path}")
    return out_df


# ------------------------------------------------------------------ Inference 3 lớp (cho 05_multimodal_fusion)
class ForestFuelInference:
    """Suy luận checkpoint 3 lớp: xác suất đã hiệu chỉnh (T) từng lớp + fuel_prob = P1 + P2.
    Bổ sung, KHÔNG sửa `ForestSegmentationInference` nhị phân cũ (ml_pipeline/models/forest_seg/model_unet.py)."""

    def __init__(self, model: nn.Module, device: str, temperature: float, fuel_threshold: float, arch_name: str) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.temperature, self.fuel_threshold, self.arch_name = float(temperature), float(fuel_threshold), arch_name

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path, device: str = "cpu") -> "ForestFuelInference":
        p = torch.load(ckpt_path, map_location=device, weights_only=False)
        if int(p.get("num_classes", 0)) != NUM_CLASSES:
            raise ValueError(f"Checkpoint có num_classes={p.get('num_classes')} (cần {NUM_CLASSES}); dùng ForestSegmentationInference cho model nhị phân.")
        arch = {"smp_segformer_mit_b2": "segformer-b2", "smp_unetpp_resnet34": "unetpp-resnet34"}.get(p["arch_name"], "local-unet")
        model, _ = build_model(arch, pretrained=False)
        model.load_state_dict(p["state_dict"])
        return cls(model, device, p.get("temperature", 1.0), p.get("fuel_threshold", 0.5), p["arch_name"])

    @torch.no_grad()
    def predict_proba(self, image_9ch: np.ndarray) -> np.ndarray:
        """(9,H,W) -> (3,H,W) xác suất softmax đã chia nhiệt độ: [P0 non_burnable, P1 dense_forest, P2 surface_fuel]."""
        x = torch.from_numpy(np.clip(np.nan_to_num(image_9ch.astype(np.float32)), 0.0, 1.0))[None]
        h, w = x.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        logits = self.model(x.to(self.device))[:, :, :h, :w]
        return F.softmax(logits.float() / self.temperature, dim=1)[0].cpu().numpy()

    def predict_fuel_prob(self, image_9ch: np.ndarray) -> np.ndarray:
        p = self.predict_proba(image_9ch)
        return (p[1] + p[2]).astype(np.float32)

    def predict_grid_features(self, image_9ch: np.ndarray, scl: np.ndarray | None = None) -> dict[str, float]:
        """Đặc trưng cấp patch/ô lưới cho 05_multimodal_fusion (bỏ pixel mây theo SCL nếu có)."""
        p = self.predict_proba(image_9ch)
        fuel = p[1] + p[2]
        gate = fuel >= self.fuel_threshold
        cls = np.where(gate, 1 + np.argmax(p[1:], axis=0), 0)
        valid = np.ones(cls.shape, dtype=bool) if scl is None else ~np.isin(scl, step2.SCL_INVALID)
        if not valid.any():
            valid[:] = True
        return {
            "forest_ratio": float((cls == 1)[valid].mean()), "surface_fuel_ratio": float((cls == 2)[valid].mean()),
            "fuel_ratio": float(gate[valid].mean()), "fuel_prob_mean": float(fuel[valid].mean()),
            "p_non_burnable_mean": float(p[0][valid].mean()),
        }

    def predict_from_bands6(self, six: np.ndarray, scl: np.ndarray | None = None) -> dict[str, float]:
        """(6,H,W) [B02,B03,B04,B08,B11,B12] phản xạ [0,1] -> đặc trưng lưới (tự tính NDVI/NDMI/NBR)."""
        return self.predict_grid_features(step2.compute_9ch(six), scl)


# ------------------------------------------------------------------ Modal (T4 GPU) + Volume
def ensure_label_rasters(raw_root: Path) -> None:
    """Tải ESA WorldCover (nhãn) + Hansen lossyear vào Volume (chỉ lần đầu). STAC mode không cần treecover/gain."""
    import requests
    from concurrent.futures import ThreadPoolExecutor

    jobs = []
    for lat in range(6, 24, 3):
        for lon in range(102, 111, 3):
            f = f"ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map.tif"
            jobs.append((f"{WC_BASE}/{f}", raw_root / "worldcover_10m" / f))
    for c in ("10N_100E", "20N_100E", "30N_100E"):
        f = f"Hansen_GFC-2024-v1.12_lossyear_{c}.tif"
        jobs.append((f"{HANSEN_BASE}/{f}", raw_root / "hansen_gfc_2000_2025" / f))

    def dl(job) -> str:
        url, dst = job
        if dst.is_file() and dst.stat().st_size > 1024:
            return "cached"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as r:
            if r.status_code == 404:
                return "404"
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(4 << 20):
                    fh.write(chunk)
        tmp.replace(dst)
        return "downloaded"

    with ThreadPoolExecutor(4) as ex:
        stats = list(ex.map(dl, jobs))
    print(f"[Modal] raster nhãn: {pd.Series(stats).value_counts().to_dict()}")


def ensure_real_patches(n_min: int = 450, commit=None) -> None:
    """Nếu Volume chưa đủ >= n_min patch Sentinel-2 THẬT thì tải ngay trên container, rồi lưu lại Volume."""
    vol_dir = step2.PATCHES_V2_DIR
    backup = vol_dir / "_manifest_v2.parquet"

    def ok(df: pd.DataFrame) -> bool:
        return (len(df) >= n_min and bool((df["source"] == "sentinel2_l2a_stac").all())
                and all(step2.resolve_project_path(p).is_file() for p in df["patch_path"]))

    if backup.is_file() and ok(pd.read_parquet(backup)):
        step2.MANIFEST_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(backup, step2.MANIFEST_V2_PATH)
        print(f"[Modal] Volume đã có đủ patch STAC thật ({len(pd.read_parquet(backup))}) -> bỏ qua bước tải.")
        return
    print("[Modal] Volume chưa đủ patch STAC thật -> tải trên container...")
    ensure_label_rasters(vol_dir / "_raw")
    if commit:
        commit()
    df = step2.build_fuel_patches_v2(source="stac", n_target=450, fetch_workers=12, progress_cb=commit)
    if commit:
        commit()  # lưu tiến độ để lần sau chạy tiếp (resume)
    if len(df) < n_min or (df["source"] != "sentinel2_l2a_stac").any():
        raise RuntimeError(f"Chỉ có {len(df)}/{n_min} patch STAC thật; chạy lại để tải tiếp (đã lưu tiến độ trên Volume).")
    shutil.copy(step2.MANIFEST_V2_PATH, backup)
    if commit:
        commit()


try:
    import modal

    app = modal.App("wildfire-forest-seg-prod")
    vol = modal.Volume.from_name("wildfire-forest-seg-data", create_if_missing=True)
except ImportError:  # chạy local không cần modal
    modal, app, vol = None, None, None


def _keep_names(root: Path, n: int, mask: bool) -> set[str]:
    import itertools

    keep: set[str] = set()
    if not root.is_dir():
        return keep
    if mask:
        for s in itertools.islice(root.glob("*_sat.jpg"), n):
            keep |= {s.name, s.name.replace("_sat.jpg", "_mask.png")}
    else:
        per_cls = max(1, n // 10)
        for c in sorted(p for p in root.iterdir() if p.is_dir()):
            keep |= {f.name for f in itertools.islice(c.glob("*.jpg"), per_cls)}
    return keep


if app is not None:
    _RAW = PROJECT_ROOT / "data" / "01_forest_segmentation" / "raw"
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11").apt_install("libgl1", "libglib2.0-0")
        .pip_install("numpy", "pandas", "pyarrow", "torch", "torchvision", "segmentation-models-pytorch>=0.3.4", "timm",
                     "rasterio", "pillow", "matplotlib", "requests", "pyyaml")
        .env({"PYTHONPATH": "/app"})
        .add_local_dir(str(PROJECT_ROOT / "ml_pipeline"), "/app/ml_pipeline", ignore=["**/__pycache__", "_archive_later_stages/**"])
        # processed/: giữ grid + manifest v1; LOẠI patches_v2 & manifest v2 local (có thể là synthetic) — bản thật nằm trên Volume
        .add_local_dir(str(PROJECT_ROOT / "data/01_forest_segmentation/processed"), "/app/data/01_forest_segmentation/processed",
                       ignore=lambda p: "patches_v2" in Path(p).as_posix() or Path(p).name == "sentinel2_worldcover_manifest_v2.parquet")
    )
    if (_RAW / "deepglobe_landcover" / "train").is_dir():
        _dg = _keep_names(_RAW / "deepglobe_landcover" / "train", 400, True)
        _IMAGE = _IMAGE.add_local_dir(str(_RAW / "deepglobe_landcover" / "train"), "/app/data/01_forest_segmentation/raw/deepglobe_landcover/train",
                                      ignore=lambda p: Path(p).name not in _dg)
    if (_RAW / "EuroSAT_RGB").is_dir():
        _es = _keep_names(_RAW / "EuroSAT_RGB", 400, False)
        _IMAGE = _IMAGE.add_local_dir(str(_RAW / "EuroSAT_RGB"), "/app/data/01_forest_segmentation/raw/EuroSAT_RGB",
                                      ignore=lambda p: Path(p).name not in _es)

    @app.function(image=_IMAGE, gpu="T4", timeout=6 * 3600, memory=16384, volumes={VOL_MOUNT: vol})
    def remote_train(epochs: int, batch_size: int, lr: float, arch: str, pretrain_samples: int) -> dict[str, bytes]:
        raw_root = Path(VOL_MOUNT) / "_raw"
        step2.WORLDCOVER_DIR, step2.HANSEN_DIR = raw_root / "worldcover_10m", raw_root / "hansen_gfc_2000_2025"
        ensure_real_patches(n_min=450, commit=vol.commit)
        res = train_pipeline("modal-prod", epochs, batch_size, lr, arch, pretrain_samples)
        out = {k: (MODELS_OUT_DIR / k).read_bytes() for k in (MODE_CFG["modal-prod"]["ckpt"], MODE_CFG["modal-prod"]["metrics"])}
        out["preview.png"] = (PROJECT_ROOT / res["preview_plot"]).read_bytes()
        if GRID_PREDS_PATH.is_file():
            out["grid_preds.parquet"] = GRID_PREDS_PATH.read_bytes()
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 01 production training")
    ap.add_argument("--mode", choices=list(MODE_CFG), default="local-test")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--arch", choices=["auto", "segformer-b2", "unetpp-resnet34", "local-unet"], default="auto")
    ap.add_argument("--pretrain-samples", type=int, default=None)
    a = ap.parse_args()

    if a.mode == "modal-prod":
        if app is None:
            sys.exit("Thiếu package modal: pip install modal && modal setup")
        cfg = MODE_CFG["modal-prod"]
        with modal.enable_output():
            with app.run():
                bundle = remote_train.remote(a.epochs or cfg["epochs"], a.batch_size or cfg["batch"], a.lr, a.arch,
                                             cfg["pretrain"] if a.pretrain_samples is None else a.pretrain_samples)
        MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        for name in (cfg["ckpt"], cfg["metrics"]):
            (MODELS_OUT_DIR / name).write_bytes(bundle[name])
        (REPORTS_DIR / "01_forest_seg_modal-prod_preview.png").write_bytes(bundle["preview.png"])
        if "grid_preds.parquet" in bundle:
            GRID_PREDS_PATH.parent.mkdir(parents=True, exist_ok=True)
            GRID_PREDS_PATH.write_bytes(bundle["grid_preds.parquet"])
        res = json.loads(bundle[cfg["metrics"]])
    else:
        res = train_pipeline(a.mode, a.epochs, a.batch_size, a.lr, a.arch, a.pretrain_samples)
    keep = {k: res[k] for k in ("model", "mode", "data_provenance", "calibration", "test_fuel_gate", "targets_met", "commercial_valid", "checkpoint_path")}
    keep["test_miou"] = res["test_gated"]["miou"]
    print(json.dumps(keep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
