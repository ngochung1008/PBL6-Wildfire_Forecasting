"""Huấn luyện Model 2: YOLOv8 (FASDD HuggingFace) + ConvNeXt (HPWREN FIgLib)."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from ml_pipeline.core.config.settings import MODEL_ARTIFACT_DIRS, SMOKE_DET_DATA_DIR
from ml_pipeline.models.smoke_det.crawl_smoke_datasets import crawl_figlib
from ml_pipeline.models.smoke_det.smoke_detector import build_smoke_classifier, preprocess_rgb_tensor

FASDD_HF_ZIP_URL = "https://huggingface.co/datasets/seawsurf/fire_smoke_dataset_fasdd_cv/resolve/main/FASDD_CV.zip"


def download_and_extract_fasdd_balanced(
    out_dir: Path = SMOKE_DET_DATA_DIR / "fasdd",
    max_per_split: dict[str, int] | None = None,
) -> Path:
    """Tải `FASDD_CV.zip` từ HuggingFace và trích xuất tập con cân bằng 4 nhóm ảnh chuẩn YOLO."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "FASDD_CV.zip"
    limits = max_per_split or {"train": 3600, "valid": 800, "test": 800}

    if not zip_path.is_file():
        print(f"[Model 2 FASDD] Downloading archive from {FASDD_HF_ZIP_URL} ...")
        with requests.get(FASDD_HF_ZIP_URL, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()
        names_yaml = next((n for n in all_names if n.endswith("data.yaml")), None)
        class_names = {0: "fire", 1: "smoke"}
        if names_yaml:
            raw_yaml = yaml.safe_load(zf.read(names_yaml).decode("utf-8"))
            raw_names = raw_yaml.get("names", class_names)
            class_names = (
                {i: str(v) for i, v in enumerate(raw_names)}
                if isinstance(raw_names, list)
                else {int(k): str(v) for k, v in raw_names.items()}
            )

        name_set = set(all_names)
        for src_split, dst_split in [("train", "train"), ("valid", "val"), ("test", "test")]:
            img_dir = out_dir / "images" / dst_split
            lbl_dir = out_dir / "labels" / dst_split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            prefix = f"{src_split}/images/"
            buckets: dict[str, list[str]] = defaultdict(list)
            for member in all_names:
                if member.startswith(prefix) and member.lower().endswith((".jpg", ".jpeg", ".png")):
                    tag = Path(member).name.split("_", 1)[0]
                    buckets[tag].append(member)

            cap = limits.get(src_split, 800)
            per_bucket = max(1, cap // max(1, len(buckets)))
            selected: list[str] = []
            for items in buckets.values():
                selected.extend(items[:per_bucket])

            for member in selected[:cap]:
                fname = Path(member).name
                stem = Path(member).stem
                (img_dir / fname).write_bytes(zf.read(member))
                lbl_member = f"{src_split}/labels/{stem}.txt"
                (lbl_dir / f"{stem}.txt").write_bytes(zf.read(lbl_member) if lbl_member in name_set else b"")

    yaml_out = out_dir / "data.yaml"
    yaml_cfg = {
        "path": out_dir.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }
    yaml_out.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")
    return yaml_out


def train_yolov8_smoke(
    data_yaml: Path,
    out_dir: Path = MODEL_ARTIFACT_DIRS["smoke_det"],
    model_name: str = "yolov8n.pt",
    epochs: int = 12,
    imgsz: int = 640,
    batch: int = 32,
    device: str | int = 0,
) -> dict[str, Any]:
    """Huấn luyện YOLOv8 trên FASDD và đánh giá `mAP50`, `Precision`, `Recall`, `F1` trên Test split."""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / "yolo_runs"
    yolo = YOLO(model_name)
    yolo.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(run_dir),
        name="fasdd_smoke",
        exist_ok=True,
        verbose=False,
    )
    best_src = Path(yolo.trainer.best)
    best_dst = out_dir / "yolo_smoke_best.pt"
    shutil.copy2(best_src, best_dst)

    eval_yolo = YOLO(str(best_dst))
    val_res = eval_yolo.val(data=str(data_yaml), split="test", imgsz=imgsz, device=device, verbose=False)
    res = val_res.results_dict
    prec = float(res.get("metrics/precision(B)", 0.0))
    rec = float(res.get("metrics/recall(B)", 0.0))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    map50 = float(res.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(res.get("metrics/mAP50-95(B)", 0.0))

    return {
        "detector_arch": model_name,
        "test_mAP50": round(map50, 4),
        "test_mAP50_95": round(map50_95, 4),
        "test_precision": round(prec, 4),
        "test_recall": round(rec, 4),
        "test_f1": round(f1, 4),
        "yolo_weights": str(best_dst),
    }


class _FIgLibFrameDataset(Dataset):
    """Dataset ảnh camera tháp canh FIgLib phục vụ huấn luyện phân loại khói."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.paths = df["local_path"].tolist()
        self.labels = df["has_smoke"].astype(np.float32).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.paths[idx]).convert("RGB")
        return preprocess_rgb_tensor(img, size=224), torch.tensor(self.labels[idx], dtype=torch.float32)


def train_figlib_convnext(
    out_dir: Path = MODEL_ARTIFACT_DIRS["smoke_det"],
    figlib_dir: Path = SMOKE_DET_DATA_DIR / "figlib",
    max_sequences: int = 24,
    frames_per_seq: int = 6,
    epochs: int = 6,
    batch_size: int = 16,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Tải và huấn luyện ConvNeXt-Tiny trên HPWREN FIgLib (chia tách theo `sequence_id`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = crawl_figlib(out_dir=figlib_dir, max_sequences=max_sequences, frames_per_sequence=frames_per_seq, metadata_only=False)
    df = df[df["local_path"].apply(lambda p: bool(p) and Path(p).is_file())].copy()
    if df.empty:
        return {"figlib_status": "no_frames_downloaded"}

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]
    if test_df.empty:
        test_df = train_df.tail(max(2, len(train_df) // 5))

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, arch_name = build_smoke_classifier("convnext_tiny", pretrained=True)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(_FIgLibFrameDataset(train_df), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(_FIgLibFrameDataset(test_df), batch_size=batch_size, shuffle=False)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            opt.step()

    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for x, y in test_loader:
            probs.extend(torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy().tolist())
            trues.extend(y.numpy().tolist())

    y_true = np.asarray(trues, dtype=np.int32)
    y_prob = np.asarray(probs, dtype=np.float32)
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    p_s, r_s, f1_s, _ = precision_recall_fscore_support(y_true, (y_prob >= 0.5).astype(int), average="binary", zero_division=0)
    ckpt_path = out_dir / "figlib_convnext.pt"
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "arch_name": arch_name}, ckpt_path)
    return {
        "classifier_arch": arch_name,
        "n_sequences": int(df["sequence_id"].nunique()),
        "n_test_frames": int(len(test_df)),
        "figlib_pr_auc": round(pr_auc, 4),
        "figlib_precision": round(float(p_s), 4),
        "figlib_recall": round(float(r_s), 4),
        "figlib_f1": round(float(f1_s), 4),
        "convnext_weights": str(ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 2 (YOLOv8 FASDD + ConvNeXt FIgLib)")
    parser.add_argument("--epochs-yolo", type=int, default=12)
    parser.add_argument("--epochs-cls", type=int, default=6)
    parser.add_argument("--max-train", type=int, default=3600)
    args = parser.parse_args()

    out_dir = MODEL_ARTIFACT_DIRS["smoke_det"]
    data_yaml = download_and_extract_fasdd_balanced(max_per_split={"train": args.max_train, "valid": 800, "test": 800})
    dev = 0 if torch.cuda.is_available() else "cpu"
    yolo_m = train_yolov8_smoke(data_yaml, out_dir=out_dir, epochs=args.epochs_yolo, device=dev)
    cls_m = train_figlib_convnext(out_dir=out_dir, epochs=args.epochs_cls)
    combined = {"model": "Model 2 (Smoke Plume Detection)", **yolo_m, **cls_m}
    (out_dir / "metrics.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
