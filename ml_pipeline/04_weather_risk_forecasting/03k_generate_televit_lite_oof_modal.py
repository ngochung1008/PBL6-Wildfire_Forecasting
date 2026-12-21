"""Step 2 (Stage 05 v5 — Hướng 1): Generate STRICTLY CAUSAL 2-fold Out-of-Fold predictions
from `TeleViT_VN_Lite` (431K params, Cell-Native Asymmetric Spatial-Biased Transformer)
covering `2022-07-01..2026-11-13` (exact 734,620 rows, 0 NaNs) on 2 parallel Modal L4 GPUs.

Causal Folds:
  - Fold A (`fold_a_train`):
      * Standardize strictly on <= 2021-12-31
      * Train: 2012-01-01..2021-12-31 | Early-stop: 2022-01-01..2022-06-30
      * OOF Predict: 2022-07-01..2024-06-30
  - Fold B (`fold_b_valtest`):
      * Standardize strictly on <= 2023-12-31
      * Train: 2012-01-01..2023-12-31 | Early-stop: 2024-01-01..2024-06-30
      * OOF Predict: 2024-07-01..2026-11-13

Outputs (strictly isolated under models/fusion_v5/):
  - models/fusion_v5/stage04_televit_lite_oof_2022h2_2026.parquet
  - models/fusion_v5/televit_lite_oof_meta.json
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
LOCAL_OUT_DIR = PROJECT_ROOT / "models" / "fusion_v5"

VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v3.parquet"

HORIZON_TARGET = {"24h": "target_fire_24h", "48h": "target_fire_48h", "72h": "target_fire_72h"}
NON_FEATURE_COLS = {"grid_id", "issue_date", "year", "ecoregion", "target_fire_24h", "target_fire_48h", "target_fire_72h"}
FOCUS_ECOREGIONS = {"dong_nam_bo", "bac_trung_bo", "dong_bac"}

FOLDS = {
    "fold_a_train": {
        "tr_end": "2021-12-31",
        "va_start": "2022-01-01", "va_end": "2022-06-30",
        "oof_start": "2022-07-01", "oof_end": "2024-06-30",
    },
    "fold_b_valtest": {
        "tr_end": "2023-12-31",
        "va_start": "2024-01-01", "va_end": "2024-06-30",
        "oof_start": "2024-07-01", "oof_end": "2026-11-13",
    },
}

app = modal.App("wildfire-televit-lite-oof")
vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=False)
_IMG = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "torch")
)


@app.function(image=_IMG, gpu="L4", cpu=8.0, memory=32768, timeout=1800, volumes={VOL_MOUNT: vol})
def train_televit_oof_fold(fold_name: str) -> dict[str, Any]:
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score
    from torch.utils.data import DataLoader, Dataset

    t0 = time.time()
    cfg = FOLDS[fold_name]
    print(f"[TeleViT-Lite OOF {fold_name}] cfg={cfg}", flush=True)

    df = pd.read_parquet(VOL_DATA_PATH)
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    unique_dates = np.array(sorted(df["issue_date"].unique().tolist()))
    unique_grids = sorted(df["grid_id"].unique().tolist())
    n_t, n_g = len(unique_dates), len(unique_grids)
    assert n_g == 460 and len(df) == n_t * n_g

    eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {e: i for i, e in enumerate(eco_cats)}
    eco_ids = df.iloc[:n_g]["ecoregion"].astype(str).map(eco_map).to_numpy(dtype=np.int64)
    eco_names_g = df.iloc[:n_g]["ecoregion"].astype(str).tolist()
    focus_eco_g = np.array([1.0 if e in FOCUS_ECOREGIONS else 0.0 for e in eco_names_g], dtype=np.float32)

    lats = np.array([int(g.split("_")[2]) / 100.0 for g in unique_grids], dtype=np.float32)
    lons = np.array([int(g.split("_")[3]) / 100.0 for g in unique_grids], dtype=np.float32)
    r_raw = np.round((lats.max() - lats) / 0.25).astype(np.int64)
    c_raw = np.round((lons - lons.min()) / 0.25).astype(np.int64)

    num_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X_raw = df[num_cols].to_numpy(dtype=np.float32).reshape(n_t, n_g, len(num_cols))
    Y_all = np.stack([df[HORIZON_TARGET[h]].to_numpy(dtype=np.float32).reshape(n_t, n_g) for h in ("24h", "48h", "72h")], axis=-1)
    cloud_2d = df["cloud_obscured"].to_numpy(dtype=np.float32).reshape(n_t, n_g)
    fresh_2d = (df["fire_self_3d"].to_numpy(dtype=np.float32).reshape(n_t, n_g) == 0.0).astype(np.float32)

    # STRICT causal standardization on <= tr_end ONLY
    tr_mask = unique_dates <= cfg["tr_end"]
    mu = X_raw[tr_mask].reshape(-1, len(num_cols)).mean(axis=0)
    sd = np.maximum(X_raw[tr_mask].reshape(-1, len(num_cols)).std(axis=0), 1e-4)
    X_std = np.clip((X_raw - mu) / sd, -8.0, 8.0).astype(np.float32)

    key_names = [
        k for k in (
            "vpd_max_kpa", "fwi", "rain_mm", "ffmc", "vn_fire_1d", "eco_fire_1d",
            "eco_vpd_mean", "eco_fwi_mean", "sin_doy", "cos_doy", "t2m_max", "rh_min",
        )
        if k in num_cols
    ]
    key_ix = [num_cols.index(k) for k in key_names]
    clim_parts = [X_std[:, :, key_ix].mean(axis=1)]
    for e_i in range(len(eco_cats)):
        em = eco_ids == e_i
        clim_parts.append(X_std[:, em][:, :, key_ix[:4]].mean(axis=1))
    clim_stream = np.concatenate(clim_parts, axis=1).astype(np.float32)

    seq_len = 14
    t_tr = np.flatnonzero(tr_mask & (np.arange(n_t) >= seq_len - 1))
    t_va = np.flatnonzero((unique_dates >= cfg["va_start"]) & (unique_dates <= cfg["va_end"]))
    t_oo = np.flatnonzero((unique_dates >= cfg["oof_start"]) & (unique_dates <= cfg["oof_end"]))
    print(f"  [Split] train={len(t_tr)}d | val={len(t_va)}d | oof={len(t_oo)}d", flush=True)

    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    dist_mat = (np.sqrt(dlat ** 2 + dlon ** 2) / 5.0).astype(np.float32)
    adj_1hop = (np.maximum(np.abs(r_raw[:, None] - r_raw[None, :]), np.abs(c_raw[:, None] - c_raw[None, :])) == 1).astype(np.float32)
    same_eco = (eco_ids[:, None] == eco_ids[None, :]).astype(np.float32)
    np.fill_diagonal(same_eco, 0.0)
    E_agg = np.zeros((len(eco_cats), n_g), dtype=np.float32)
    for e_i in range(len(eco_cats)):
        m = eco_ids == e_i
        if np.any(m):
            E_agg[e_i, m] = 1.0 / float(m.sum())

    class GridDS(Dataset):
        def __init__(self, t_indices: np.ndarray) -> None:
            self.t_indices = t_indices

        def __len__(self) -> int:
            return len(self.t_indices)

        def __getitem__(self, idx: int):
            ti = int(self.t_indices[idx])
            return (
                X_std[ti - seq_len + 1 : ti + 1],
                clim_stream[ti - seq_len + 1 : ti + 1],
                Y_all[ti],
                cloud_2d[ti],
                fresh_2d[ti],
            )

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.drop_prob == 0.0 or not self.training:
                return x
            kp = 1.0 - self.drop_prob
            return x.div(kp) * x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(kp)

    class TemporalDilatedBlock(nn.Module):
        def __init__(self, h_dim: int, dilation: int, dropout: float = 0.35) -> None:
            super().__init__()
            self.pad = 2 * dilation
            self.conv = nn.Conv1d(h_dim, h_dim, kernel_size=3, dilation=dilation)
            self.bn = nn.BatchNorm1d(h_dim)
            self.drop = nn.Dropout(dropout)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            b, l, n, dim = h.shape
            x = h.permute(0, 2, 3, 1).reshape(b * n, dim, l)
            y = self.drop(F.gelu(self.bn(self.conv(F.pad(x, (self.pad, 0))))))
            return h + y.reshape(b, n, dim, l).permute(0, 3, 1, 2)

    class SpatialBiasedTransformerBlock(nn.Module):
        def __init__(self, d_model: int, nhead: int, dim_ff: int, n_local: int, dropout: float = 0.35, drop_path: float = 0.15) -> None:
            super().__init__()
            self.nhead = nhead
            self.head_dim = d_model // nhead
            self.n_local = n_local
            self.attn_drop = dropout
            self.norm1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, d_model * 3)
            self.proj = nn.Linear(d_model, d_model)
            self.proj_drop = nn.Dropout(dropout)
            self.dp1 = DropPath(drop_path)
            self.alpha_h = nn.Parameter(torch.zeros(1, nhead, 1, 1))
            self.beta_1hop_h = nn.Parameter(torch.full((1, nhead, 1, 1), 0.5))
            self.beta_eco_h = nn.Parameter(torch.full((1, nhead, 1, 1), 0.1))
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(dim_ff, d_model), nn.Dropout(dropout),
            )
            self.dp2 = DropPath(drop_path)

        def forward(self, x: torch.Tensor, dist_m: torch.Tensor, adj_m: torch.Tensor, eco_m: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            h = self.norm1(x)
            qkv = self.qkv(h).view(B, T, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            bias_loc = (
                -F.softplus(self.alpha_h) * dist_m.view(1, 1, self.n_local, self.n_local)
                + self.beta_1hop_h * adj_m.view(1, 1, self.n_local, self.n_local)
                + self.beta_eco_h * eco_m.view(1, 1, self.n_local, self.n_local)
            )
            attn_bias = torch.zeros((1, self.nhead, T, T), dtype=q.dtype, device=q.device)
            attn_bias[:, :, : self.n_local, : self.n_local] = bias_loc.to(q.dtype)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=self.attn_drop if self.training else 0.0)
            out = out.transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.dp1(self.proj_drop(self.proj(out)))
            x = x + self.dp2(self.ffn(self.norm2(x)))
            return x

    class TeleViTVNLite(nn.Module):
        def __init__(self, in_f: int, c_clim: int, n_local: int, n_eco: int, seq_len_: int, d_model: int = 96, nhead: int = 4, dim_ff: int = 192, n_layers: int = 3, dropout: float = 0.35, drop_path: float = 0.15) -> None:
            super().__init__()
            self.n_local = n_local
            self.eco_emb = nn.Embedding(n_eco, 8)
            self.in_proj = nn.Sequential(nn.Linear(in_f, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.15))
            self.tm1 = TemporalDilatedBlock(d_model, 1, dropout)
            self.tm2 = TemporalDilatedBlock(d_model, 2, dropout)
            self.tm4 = TemporalDilatedBlock(d_model, 4, dropout)
            self.loc_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.eco_tok_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.tok_clim = nn.Sequential(nn.Linear(c_clim, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.type_emb = nn.Parameter(torch.randn(3, d_model) * 0.02)
            self.pos_loc = nn.Parameter(torch.randn(1, n_local, d_model) * 0.02)
            self.pos_eco = nn.Parameter(torch.randn(1, n_eco, d_model) * 0.02)
            self.pos_clim = nn.Parameter(torch.randn(1, seq_len_, d_model) * 0.02)
            self.blocks = nn.ModuleList([SpatialBiasedTransformerBlock(d_model, nhead, dim_ff, n_local, dropout, drop_path) for _ in range(n_layers)])
            self.norm_out = nn.LayerNorm(d_model)
            self.head = nn.Sequential(nn.Linear(d_model * 3 + 8, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 3))

        def forward(self, x_seq, clim_seq, eco_t, e_agg, dist_m, adj_m, eco_m):
            B = x_seq.size(0)
            h = self.tm4(self.tm2(self.tm1(self.in_proj(x_seq))))
            h_last = h[:, -1]
            h_mean3 = h[:, -3:].mean(dim=1)
            t_loc_base = self.loc_proj(torch.cat([h_last, h_mean3], dim=-1))
            t_loc = t_loc_base + self.pos_loc + self.type_emb[0]
            t_eco = self.eco_tok_proj(torch.einsum("en,bnd->bed", e_agg.to(t_loc_base.dtype), t_loc_base)) + self.pos_eco + self.type_emb[1]
            t_clm = self.tok_clim(clim_seq) + self.pos_clim + self.type_emb[2]
            tokens = torch.cat([t_loc, t_eco, t_clm], dim=1)
            for blk in self.blocks:
                tokens = blk(tokens, dist_m, adj_m, eco_m)
            z_loc = self.norm_out(tokens)[:, : self.n_local, :]
            eb = self.eco_emb(eco_t).unsqueeze(0).expand(B, -1, -1)
            return self.head(torch.cat([z_loc, h_last, h_mean3, eb], dim=-1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eco_t = torch.from_numpy(eco_ids).to(device)
    e_agg_t = torch.from_numpy(E_agg).to(device)
    dist_t = torch.from_numpy(dist_mat).to(device)
    adj_t = torch.from_numpy(adj_1hop).to(device)
    same_eco_t = torch.from_numpy(same_eco).to(device)
    focus_t = torch.from_numpy(focus_eco_g).to(device).view(1, n_g, 1)

    torch.manual_seed(42 if fold_name == "fold_a_train" else 142)
    np.random.seed(42 if fold_name == "fold_a_train" else 142)
    model = TeleViTVNLite(len(num_cols), clim_stream.shape[1], n_g, len(eco_cats), seq_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=4e-2)
    epochs = 26
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    tr_dl = DataLoader(GridDS(t_tr), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(GridDS(t_va), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)
    oo_dl = DataLoader(GridDS(t_oo), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)

    @torch.no_grad()
    def eval_dl(dl: DataLoader):
        model.eval()
        ps, ys, fs = [], [], []
        for xb, cb_s, yb, _, fb in dl:
            xb = xb.to(device, non_blocking=True)
            cb_s = cb_s.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb, cb_s, eco_t, e_agg_t, dist_t, adj_t, same_eco_t)
            ps.append(torch.sigmoid(logits).float().cpu().numpy().reshape(-1, 3))
            ys.append(yb.numpy().reshape(-1, 3))
            fs.append(fb.numpy().reshape(-1))
        return np.concatenate(ps, axis=0), np.concatenate(ys, axis=0), np.concatenate(fs, axis=0)

    best_score, best_state, best_ep, stale = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        te0 = time.time()
        model.train()
        tr_loss, n_step = 0.0, 0
        for xb, cb_s, yb, clb, fb in tr_dl:
            xb = xb.to(device, non_blocking=True)
            cb_s = cb_s.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            clb = clb.to(device, non_blocking=True).unsqueeze(-1)
            fb = fb.to(device, non_blocking=True).unsqueeze(-1)
            w = torch.ones_like(yb)
            w = torch.where((yb == 0.0) & (clb == 1.0), torch.full_like(w, 0.75), w)
            w = torch.where((yb == 1.0) & (fb == 1.0), w * 1.20, w)
            w = w * (1.0 + 0.30 * focus_t)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb, cb_s, eco_t, e_agg_t, dist_t, adj_t, same_eco_t)
                loss = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
            n_step += 1
        sched.step()
        pv, yv, fv = eval_dl(va_dl)
        fm = fv == 1.0
        ap_all = [float(average_precision_score(yv[:, j], pv[:, j])) for j in range(3)]
        ap_fr = [float(average_precision_score(yv[fm, j], pv[fm, j])) for j in range(3)]
        score = 0.65 * float(np.mean(ap_all)) + 0.35 * float(np.mean(ap_fr))
        print(f"  [{fold_name} ep={ep:02d}] loss={tr_loss/max(n_step,1):.5f} val_ap={[round(x,4) for x in ap_all]} fr_ap={[round(x,4) for x in ap_fr]} score={score:.5f} ({time.time()-te0:.1f}s)", flush=True)
        if score > best_score:
            best_score, best_ep, stale = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 7:
                print(f"  [{fold_name}] Early stop at ep={ep} (best ep={best_ep}, score={best_score:.5f})", flush=True)
                break

    model.load_state_dict(best_state)
    po, yo, _ = eval_dl(oo_dl)
    oof_ap = [round(float(average_precision_score(yo[:, j], po[:, j])), 5) for j in range(3)]
    oo_dates = unique_dates[t_oo]
    df_oo = pd.DataFrame({
        "issue_date": np.repeat(oo_dates, n_g),
        "grid_id": np.tile(unique_grids, len(oo_dates)),
        "tv_lite_24h": po[:, 0].astype(np.float32),
        "tv_lite_48h": po[:, 1].astype(np.float32),
        "tv_lite_72h": po[:, 2].astype(np.float32),
    })
    buf = io.BytesIO()
    df_oo.to_parquet(buf, index=False, compression="zstd")
    return {
        "fold": fold_name,
        "parquet_bytes": buf.getvalue(),
        "best_ep": best_ep,
        "best_val_score": round(best_score, 5),
        "oof_ap": oof_ap,
        "rows": int(len(df_oo)),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    import pandas as pd

    t0 = time.time()
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with app.run():
        fa = train_televit_oof_fold.spawn("fold_a_train")
        fb = train_televit_oof_fold.spawn("fold_b_valtest")
        ra = fa.get()
        rb = fb.get()

    df_a = pd.read_parquet(io.BytesIO(ra["parquet_bytes"]))
    df_b = pd.read_parquet(io.BytesIO(rb["parquet_bytes"]))
    df_all = pd.concat([df_a, df_b], ignore_index=True).sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    nulls = int(df_all.isna().sum().sum())
    assert len(df_all) == 734_620, f"Expected 734,620 rows, got {len(df_all)}"
    assert nulls == 0, f"Found {nulls} NaNs in TeleViT-Lite OOF!"
    assert df_all.duplicated(["issue_date", "grid_id"]).sum() == 0, "Duplicate keys found!"

    out_pq = LOCAL_OUT_DIR / "stage04_televit_lite_oof_2022h2_2026.parquet"
    out_meta = LOCAL_OUT_DIR / "televit_lite_oof_meta.json"
    df_all.to_parquet(out_pq, index=False, compression="zstd")
    meta = {
        "rows": int(len(df_all)),
        "nulls": nulls,
        "date_min": str(df_all["issue_date"].min()),
        "date_max": str(df_all["issue_date"].max()),
        "fold_a": {k: v for k, v in ra.items() if k != "parquet_bytes"},
        "fold_b": {k: v for k, v in rb.items() if k != "parquet_bytes"},
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[TeleViT-Lite OOF] SAVED {len(df_all):,} rows -> {out_pq} | meta={meta}")


if __name__ == "__main__":
    main()
