"""Step 3c (Stage 04 v2 — Modal GPU): PyTorch Spatio-Temporal Dilated Causal 1D-CNN/TCN
Multi-Horizon Joint Model ([24h, 48h, 72h]) on window L=14 days over 460 canonical grid cells.

Saves full resumable checkpoint (`stage04_tcn_v2.pt`), exact aligned Val/Test predictions
(`tcn_v2_preds.npz`), and epoch history (`tcn_v2_history.json`) to `models/weather_risk_v2/`.

Upload data once (outside sandbox):
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\modal.exe volume put wildfire-stage04-v2-data data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_v2.parquet /weather_forecast_grid_features_v2.parquet

Run training on Modal GPU:
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03c_train_stage04_tcn_modal.py --mode modal
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else _HERE.parents[2]
LOCAL_OUT_DIR = PROJECT_ROOT / "models" / "weather_risk_v2"
LOCAL_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "04_weather_risk_forecasting"
    / "processed"
    / "weather_forecast_grid_features_v2.parquet"
)

VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v2.parquet"
VOL_CKPT_PATH = f"{VOL_MOUNT}/stage04_tcn_v2.pt"

NON_FEATURE_COLS = {
    "grid_id",
    "issue_date",
    "year",
    "ecoregion",
    "target_fire_24h",
    "target_fire_48h",
    "target_fire_72h",
}


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.20) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.bn1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.gelu(self.bn2(self.conv2(h))))
        return x + h


class WildfireSpatioTemporalTCN(nn.Module):
    def __init__(
        self,
        in_features: int,
        n_grids: int = 460,
        n_geos: int = 6,
        hidden: int = 128,
        dropout: float = 0.20,
        use_grid_emb: bool = True,
    ) -> None:
        super().__init__()
        self.use_grid_emb = use_grid_emb
        g_dim = 16 if use_grid_emb else 0
        self.grid_emb = nn.Embedding(n_grids, 16) if use_grid_emb else None
        self.eco_emb = nn.Embedding(n_geos, 4)
        self.in_proj = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.tcn = nn.Sequential(
            CausalConvBlock(hidden, kernel_size=3, dilation=1, dropout=dropout),
            CausalConvBlock(hidden, kernel_size=3, dilation=2, dropout=dropout),
            CausalConvBlock(hidden, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.attn_score = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + g_dim + 4, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, seq: torch.Tensor, grid_idx: torch.Tensor, eco_idx: torch.Tensor) -> torch.Tensor:
        # seq: (B, L, F)
        h = self.in_proj(seq)  # (B, L, H)
        h = self.tcn(h.transpose(1, 2)).transpose(1, 2)  # (B, L, H)
        h_last = h[:, -1, :]
        w = torch.softmax(self.attn_score(h).squeeze(-1), dim=-1)  # (B, L)
        h_attn = torch.einsum("bl,blh->bh", w, h)
        e_e = self.eco_emb(eco_idx)
        parts = [h_last, h_attn, e_e]
        if self.use_grid_emb and self.grid_emb is not None:
            parts.append(self.grid_emb(grid_idx))
        out = torch.cat(parts, dim=-1)
        return self.head(out)  # (B, 3) logits [24h, 48h, 72h]


class SlidingPanelDataset(Dataset):
    """Memory-efficient sliding causal window L over dense (T, G, F) array."""

    def __init__(
        self,
        X_tgf: np.ndarray,
        Y_tg3: np.ndarray,
        cloud_tg: np.ndarray,
        eco_g: np.ndarray,
        t_start: int,
        t_end: int,
        seq_len: int = 14,
    ) -> None:
        self.X = X_tgf
        self.Y = Y_tg3
        self.cloud = cloud_tg
        self.eco_g = eco_g
        self.t_start = t_start
        self.n_t = t_end - t_start
        self.n_g = X_tgf.shape[1]
        self.seq_len = seq_len

    def __len__(self) -> int:
        return self.n_t * self.n_g

    def __getitem__(self, idx: int):
        dt = idx // self.n_g
        g = idx % self.n_g
        t = self.t_start + dt
        seq = self.X[t - self.seq_len + 1 : t + 1, g, :]
        return seq, g, int(self.eco_g[g]), self.Y[t, g, :], float(self.cloud[t, g])


def _predict_split_fast(
    model: nn.Module,
    X_tgf_dev: torch.Tensor,
    eco_g_dev: torch.Tensor,
    t_start: int,
    t_end: int,
    seq_len: int,
    day_batch: int = 16,
) -> np.ndarray:
    """Fast GPU batched inference by chunks of days -> output shape ((t_end-t_start)*G, 3) float32 probs."""
    model.eval()
    n_g = X_tgf_dev.shape[1]
    preds = []
    grid_idx_base = torch.arange(n_g, device=X_tgf_dev.device, dtype=torch.long)
    eco_idx_base = eco_g_dev.to(dtype=torch.long)
    with torch.no_grad():
        for t0 in range(t_start, t_end, day_batch):
            t1 = min(t_end, t0 + day_batch)
            b_days = t1 - t0
            # Build (b_days, G, L, F)
            seqs = []
            for t in range(t0, t1):
                seqs.append(X_tgf_dev[t - seq_len + 1 : t + 1].transpose(0, 1))  # (G, L, F)
            xb = torch.cat(seqs, dim=0)  # (b_days*G, L, F)
            gi = grid_idx_base.repeat(b_days)
            ei = eco_idx_base.repeat(b_days)
            with torch.amp.autocast(X_tgf_dev.device.type, enabled=(X_tgf_dev.device.type == "cuda")):
                logits = model(xb, gi, ei)
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            preds.append(probs)
    return np.concatenate(preds, axis=0).astype(np.float32)


def train_tcn_pipeline(
    data_path: Path,
    epochs: int = 18,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    seq_len: int = 14,
    patience: int = 5,
    hidden: int = 128,
    dropout: float = 0.20,
    weight_decay: float = 1e-2,
    use_grid_emb: bool = True,
    resume_ckpt: Path | None = None,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TCN v2] Device={device} | loading {data_path} ...", flush=True)

    df = pd.read_parquet(data_path)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    unique_dates = df["issue_date"].unique()
    unique_grids = df["grid_id"].unique()[:460]
    n_t = len(unique_dates)
    n_g = 460
    assert len(df) == n_t * n_g, f"Panel not dense: {len(df)} != {n_t} * {n_g}"

    # Verify strict (date, grid) ordering per day
    years_t = df["year"].to_numpy(dtype=np.int16).reshape(n_t, n_g)[:, 0]
    eco_categories = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {name: idx for idx, name in enumerate(eco_categories)}
    eco_g = df.iloc[:n_g]["ecoregion"].astype(str).map(eco_map).fillna(0).to_numpy(dtype=np.int64)

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    n_f = len(feature_cols)
    print(f"[TCN v2] Dense tensor: T={n_t} x G={n_g} x F={n_f}", flush=True)

    X_raw = df[feature_cols].to_numpy(dtype=np.float32).reshape(n_t, n_g, n_f)
    Y_raw = np.stack(
        [
            df["target_fire_24h"].to_numpy(dtype=np.float32),
            df["target_fire_48h"].to_numpy(dtype=np.float32),
            df["target_fire_72h"].to_numpy(dtype=np.float32),
        ],
        axis=-1,
    ).reshape(n_t, n_g, 3)
    cloud_raw = df["cloud_obscured"].to_numpy(dtype=np.float32).reshape(n_t, n_g)

    del df

    t_train_end = int(np.searchsorted(years_t, 2023))
    t_val_end = int(np.searchsorted(years_t, 2025))
    t_train_start = seq_len - 1  # start at day 13 of 2012 so all windows have L=14 days

    # Verify exact counts match GBDT Val (336,260) and Test (313,720)
    assert (t_val_end - t_train_end) * n_g == 336_260, f"Unexpected val size: {(t_val_end - t_train_end) * n_g}"
    assert (n_t - t_val_end) * n_g == 313_720, f"Unexpected test size: {(n_t - t_val_end) * n_g}"

    # Strictly train-only standardization
    tr_slice = X_raw[:t_train_end]
    mean = tr_slice.mean(axis=(0, 1)).astype(np.float32)
    std = np.maximum(tr_slice.std(axis=(0, 1)).astype(np.float32), np.float32(1e-4))
    X_norm = np.clip((X_raw - mean) / std, -8.0, 8.0).astype(np.float32)
    del X_raw

    # Move full dense normalized tensor onto GPU VRAM (5431*460*100*4 bytes ≈ 1.0 GB — fits easily on L4/T4!)
    X_dev = torch.from_numpy(X_norm).to(device)
    Y_dev = torch.from_numpy(Y_raw).to(device)
    cloud_dev = torch.from_numpy(cloud_raw).to(device)
    eco_dev = torch.from_numpy(eco_g).to(device)

    model = WildfireSpatioTemporalTCN(
        in_features=n_f,
        n_grids=n_g,
        n_geos=len(eco_categories),
        hidden=hidden,
        dropout=dropout,
        use_grid_emb=use_grid_emb,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_ep = 1
    best_val_pr = -1.0
    best_state = None
    no_imp = 0
    history: list[dict[str, Any]] = []

    if resume_ckpt is not None and resume_ckpt.is_file():
        print(f"[TCN v2] Resuming from {resume_ckpt} ...", flush=True)
        ck = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        start_ep = int(ck["epoch"]) + 1
        best_val_pr = float(ck["best_val_pr_auc"])
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history = list(ck.get("history", []))

    n_train_days = t_train_end - t_train_start
    n_train_samples = n_train_days * n_g
    print(f"[TCN v2] Train days={n_train_days} ({n_train_samples:,} samples) | Val={(t_val_end-t_train_end)*n_g:,} | Test={(n_t-t_val_end)*n_g:,}", flush=True)

    # Precompute flat offset tensor for ultra-fast GPU window gathering (no CPU DataLoader bottleneck!)
    offsets = torch.arange(-seq_len + 1, 1, device=device, dtype=torch.long)
    rng = np.random.default_rng(42)

    y_val_np = Y_raw[t_train_end:t_val_end].reshape(-1, 3).astype(np.int8)
    y_test_np = Y_raw[t_val_end:].reshape(-1, 3).astype(np.int8)

    for ep in range(start_ep, epochs + 1):
        ts = time.time()
        model.train()
        # Sample permutation of all (t, g) indices in Python/numpy -> gather on GPU
        t_idx_all = np.repeat(np.arange(t_train_start, t_train_end, dtype=np.int32), n_g)
        g_idx_all = np.tile(np.arange(n_g, dtype=np.int32), n_train_days)
        perm = rng.permutation(n_train_samples)
        t_idx_all = t_idx_all[perm]
        g_idx_all = g_idx_all[perm]

        tot_loss = 0.0
        n_seen = 0
        for s0 in range(0, n_train_samples, batch_size):
            s1 = min(n_train_samples, s0 + batch_size)
            bt = torch.from_numpy(t_idx_all[s0:s1]).to(device=device, dtype=torch.long)
            bg = torch.from_numpy(g_idx_all[s0:s1]).to(device=device, dtype=torch.long)
            # seq: (B, L, F)
            t_win = bt.unsqueeze(1) + offsets.unsqueeze(0)  # (B, L)
            seq = X_dev[t_win, bg.unsqueeze(1), :]
            by = Y_dev[bt, bg, :]
            bc = cloud_dev[bt, bg].unsqueeze(1)
            be = eco_dev[bg]

            # Cloud-obscured negative downweight 0.75 (matches GBDT v2)
            sw = torch.where((by == 0.0) & (bc > 0.5), 0.75, 1.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(seq, bg, be)
                loss_mat = F.binary_cross_entropy_with_logits(logits, by, reduction="none") * sw
                loss = loss_mat.mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            tot_loss += float(loss.detach()) * (s1 - s0)
            n_seen += s1 - s0

        sched.step()
        val_probs = _predict_split_fast(model, X_dev, eco_dev, t_train_end, t_val_end, seq_len)
        val_prs = [float(average_precision_score(y_val_np[:, k], val_probs[:, k])) for k in range(3)]
        val_rocs = [float(roc_auc_score(y_val_np[:, k], val_probs[:, k])) for k in range(3)]
        mean_pr = float(np.mean(val_prs))
        tr_loss = tot_loss / max(1, n_seen)
        dt_s = time.time() - ts

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss, 6),
            "val_pr_auc_24h": round(val_prs[0], 5),
            "val_pr_auc_48h": round(val_prs[1], 5),
            "val_pr_auc_72h": round(val_prs[2], 5),
            "val_pr_auc_mean": round(mean_pr, 5),
            "val_roc_auc_24h": round(val_rocs[0], 5),
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "elapsed_s": round(dt_s, 1),
        }
        history.append(rec)
        print(
            f"[TCN Ep {ep:02d}/{epochs}] loss={tr_loss:.5f} | "
            f"val PR-AUC 24/48/72={val_prs[0]:.4f}/{val_prs[1]:.4f}/{val_prs[2]:.4f} "
            f"(mean={mean_pr:.5f}) | ROC24={val_rocs[0]:.4f} | {dt_s:.1f}s",
            flush=True,
        )

        if mean_pr > best_val_pr:
            best_val_pr = mean_pr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            if save_ckpt_path is not None:
                save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "state_dict": best_state,
                        "optimizer_state_dict": opt.state_dict(),
                        "scheduler_state_dict": sched.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "epoch": ep,
                        "best_val_pr_auc": best_val_pr,
                        "seq_len": seq_len,
                        "feature_cols": feature_cols,
                        "scaler_mean": mean,
                        "scaler_std": std,
                        "grid_ids": unique_grids.tolist(),
                        "ecoregion_map": eco_map,
                        "history": history,
                    },
                    save_ckpt_path,
                )
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"[TCN v2] Early stopping at epoch {ep} (best_val_pr_auc={best_val_pr:.5f})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_best = _predict_split_fast(model, X_dev, eco_dev, t_train_end, t_val_end, seq_len)
    test_best = _predict_split_fast(model, X_dev, eco_dev, t_val_end, n_t, seq_len)

    test_summary = {}
    for k, h in enumerate(("24h", "48h", "72h")):
        roc = float(roc_auc_score(y_test_np[:, k], test_best[:, k]))
        pr = float(average_precision_score(y_test_np[:, k], test_best[:, k]))
        br = float(brier_score_loss(y_test_np[:, k], test_best[:, k]))
        test_summary[h] = {"roc_auc": round(roc, 5), "pr_auc": round(pr, 5), "brier": round(br, 5)}
        print(f"[TCN v2 BEST TEST {h}] ROC={roc:.5f} | PR-AUC={pr:.5f} | Brier={br:.5f}", flush=True)

    return {
        "val_probs": val_best,
        "test_probs": test_best,
        "y_val": y_val_np,
        "y_test": y_test_np,
        "history": history,
        "best_val_pr_auc": best_val_pr,
        "test_summary": test_summary,
    }


try:
    import modal

    app = modal.App("wildfire-stage04-tcn-v2")
    vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=True)
except ImportError:
    modal, app, vol = None, None, None

if app is not None:
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("numpy", "pandas", "pyarrow", "scikit-learn", "torch")
        .env({"PYTHONPATH": "/app"})
        .add_local_file(
            str(_HERE),
            "/app/ml_pipeline/04_weather_risk_forecasting/03c_train_stage04_tcn_modal.py",
        )
    )

    @app.function(image=_IMAGE, gpu="L4", cpu=4.0, memory=16384, timeout=3600, volumes={VOL_MOUNT: vol})
    def remote_train_tcn(
        epochs: int = 18,
        batch_size: int = 2048,
        lr: float = 1.5e-3,
        seq_len: int = 14,
        patience: int = 5,
        hidden: int = 128,
        dropout: float = 0.20,
        weight_decay: float = 1e-2,
        use_grid_emb: bool = True,
        resume: bool = False,
        out_prefix: str = "tcn_v2",
    ) -> dict[str, bytes]:
        ckpt_p = Path(f"{VOL_MOUNT}/stage04_{out_prefix}.pt")
        out = train_tcn_pipeline(
            data_path=Path(VOL_DATA_PATH),
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seq_len=seq_len,
            patience=patience,
            hidden=hidden,
            dropout=dropout,
            weight_decay=weight_decay,
            use_grid_emb=use_grid_emb,
            resume_ckpt=ckpt_p if resume else None,
            save_ckpt_path=ckpt_p,
        )
        preds_p = Path(f"/tmp/{out_prefix}_preds.npz")
        np.savez_compressed(
            preds_p,
            val_24h=out["val_probs"][:, 0],
            val_48h=out["val_probs"][:, 1],
            val_72h=out["val_probs"][:, 2],
            test_24h=out["test_probs"][:, 0],
            test_48h=out["test_probs"][:, 1],
            test_72h=out["test_probs"][:, 2],
            y_val_24h=out["y_val"][:, 0],
            y_val_48h=out["y_val"][:, 1],
            y_val_72h=out["y_val"][:, 2],
            y_test_24h=out["y_test"][:, 0],
            y_test_48h=out["y_test"][:, 1],
            y_test_72h=out["y_test"][:, 2],
        )
        hist_p = Path(f"/tmp/{out_prefix}_history.json")
        hist_p.write_text(
            json.dumps(
                {
                    "best_val_pr_auc": out["best_val_pr_auc"],
                    "test_summary": out["test_summary"],
                    "history": out["history"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        vol.commit()
        return {
            f"stage04_{out_prefix}.pt": ckpt_p.read_bytes(),
            f"{out_prefix}_preds.npz": preds_p.read_bytes(),
            f"{out_prefix}_history.json": hist_p.read_bytes(),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 04 v2 Spatio-Temporal TCN trainer")
    ap.add_argument("--mode", choices=["local", "modal"], default="modal")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seq-len", type=int, default=14)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.20)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--no-grid-emb", action="store_true")
    ap.add_argument("--out-prefix", type=str, default="tcn_v2")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "modal":
        if app is None:
            sys.exit("Modal package not available.")
        with modal.enable_output():
            with app.run():
                bundle = remote_train_tcn.remote(
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seq_len=args.seq_len,
                    patience=args.patience,
                    hidden=args.hidden,
                    dropout=args.dropout,
                    weight_decay=args.weight_decay,
                    use_grid_emb=(not args.no_grid_emb),
                    resume=args.resume,
                    out_prefix=args.out_prefix,
                )
        for fname, content in bundle.items():
            (LOCAL_OUT_DIR / fname).write_bytes(content)
            print(f"[Saved] {LOCAL_OUT_DIR / fname} ({len(content) / 1e6:.2f} MB)")
    else:
        ckpt_p = LOCAL_OUT_DIR / "stage04_tcn_v2.pt"
        out = train_tcn_pipeline(
            data_path=LOCAL_DATA_PATH,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seq_len=args.seq_len,
            patience=args.patience,
            resume_ckpt=ckpt_p if args.resume else None,
            save_ckpt_path=ckpt_p,
        )
        np.savez_compressed(
            LOCAL_OUT_DIR / "tcn_v2_preds.npz",
            val_24h=out["val_probs"][:, 0],
            val_48h=out["val_probs"][:, 1],
            val_72h=out["val_probs"][:, 2],
            test_24h=out["test_probs"][:, 0],
            test_48h=out["test_probs"][:, 1],
            test_72h=out["test_probs"][:, 2],
            y_val_24h=out["y_val"][:, 0],
            y_val_48h=out["y_val"][:, 1],
            y_val_72h=out["y_val"][:, 2],
            y_test_24h=out["y_test"][:, 0],
            y_test_48h=out["y_test"][:, 1],
            y_test_72h=out["y_test"][:, 2],
        )
        (LOCAL_OUT_DIR / "tcn_v2_history.json").write_text(
            json.dumps(
                {
                    "best_val_pr_auc": out["best_val_pr_auc"],
                    "test_summary": out["test_summary"],
                    "history": out["history"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
