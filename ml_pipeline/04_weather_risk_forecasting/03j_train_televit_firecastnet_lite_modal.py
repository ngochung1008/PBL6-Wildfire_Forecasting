"""Step 1 (SeasFire-VN-Lite Architectures on Vietnam 0.25° Grid - Modal L4 GPU):
Trains 2 Vietnam-tailored lightweight adaptations of the SeasFire literature in parallel
on the EXACT SAME `/vol/weather_forecast_grid_features_v3.parquet` split, standardization,
sequence length (L=14), and weighted BCE loss as `WildfireSTGNN_v3` and `03i` originals:

  1. `TeleViT_VN_Lite` (Cell-Native Asymmetric Spatial-Biased Transformer):
     - Zero 4x4 patching, zero sea-padding, zero ConvTranspose2d upsampling.
     - Causal Dilated Conv1d (d=1,2,4) temporal encoder preserving sharp day t signal.
     - 3 Asymmetric streams: 460 cell-native local tokens + 6 ecoregion macro tokens
       + 14 daily climate-index tokens = 480 tokens total.
     - 3 Pre-Norm Transformer layers (d_model=96, nhead=4, dim_ff=192, dropout=0.35,
       DropPath=0.15) with learnable spatial distance/1-hop/same-eco attention bias
       on the 460x460 cell-to-cell quadrant.

  2. `FireCastNet_VN_Lite` (Direct-460 + 24-Regional-Hub Multi-Scale GraphCast):
     - Zero 460->64 compression bottleneck, zero blurry 3D-Conv.
     - Causal Dilated Conv1d (d=1,2,4) temporal encoder (h_dim=80).
     - 2-level Multi-Mesh: 460 real cells + 24 k-means regional hubs = 484 nodes,
       with 6-dim physical edge attributes (dlat, dlon, dist, upslope_dz, forest_bridge, is_hub_edge).
     - 2 rounds of bf16-safe GraphCast edge-node message passing (dropout=0.35, DropPath=0.10).

Isolated under `models/weather_risk_seasfire/` with `*_lite*` filenames — never touches
production / v2 / v3 / v4 / v4.5 / v4.6 / v5_fresh or original `televit_vn` / `firecastnet_vn`.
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
LOCAL_OUT_DIR = PROJECT_ROOT / "models" / "weather_risk_seasfire"

VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v3.parquet"

HORIZON_TARGET = {"24h": "target_fire_24h", "48h": "target_fire_48h", "72h": "target_fire_72h"}
NON_FEATURE_COLS = {"grid_id", "issue_date", "year", "ecoregion", "target_fire_24h", "target_fire_48h", "target_fire_72h"}
FOCUS_ECOREGIONS = {"dong_nam_bo", "bac_trung_bo", "dong_bac"}

app = modal.App("wildfire-seasfire-lite")
vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=False)
_IMG = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "torch")
)


def _load_v3_panel():
    import pandas as pd

    df = pd.read_parquet(VOL_DATA_PATH)
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    unique_dates = sorted(df["issue_date"].unique().tolist())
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

    elev_g = np.nan_to_num(df.iloc[:n_g]["elevation_mean"].to_numpy(dtype=np.float32), nan=0.0)
    forest_g = np.nan_to_num(df.iloc[:n_g]["forest_ratio"].to_numpy(dtype=np.float32), nan=0.0)

    num_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X_raw = df[num_cols].to_numpy(dtype=np.float32).reshape(n_t, n_g, len(num_cols))
    Y_all = np.stack([df[HORIZON_TARGET[h]].to_numpy(dtype=np.float32).reshape(n_t, n_g) for h in ("24h", "48h", "72h")], axis=-1)
    cloud_2d = df["cloud_obscured"].to_numpy(dtype=np.float32).reshape(n_t, n_g)
    fresh_2d = (df["fire_self_3d"].to_numpy(dtype=np.float32).reshape(n_t, n_g) == 0.0).astype(np.float32)
    years = df["year"].to_numpy(dtype=np.int16).reshape(n_t, n_g)[:, 0]

    # Standardize strictly on Train 2012-2022
    tr_t = (years >= 2012) & (years <= 2022)
    mu = X_raw[tr_t].reshape(-1, len(num_cols)).mean(axis=0)
    sd = np.maximum(X_raw[tr_t].reshape(-1, len(num_cols)).std(axis=0), 1e-4)
    X_std = np.clip((X_raw - mu) / sd, -8.0, 8.0).astype(np.float32)

    # Precompute daily climate-index stream (national + 6 ecoregions summary over key fire drivers)
    key_names = [
        k for k in (
            "vpd_max_kpa", "fwi", "rain_mm", "ffmc", "vn_fire_1d", "eco_fire_1d",
            "eco_vpd_mean", "eco_fwi_mean", "sin_doy", "cos_doy", "t2m_max", "rh_min",
        )
        if k in num_cols
    ]
    key_ix = [num_cols.index(k) for k in key_names]
    clim_parts = [X_std[:, :, key_ix].mean(axis=1)]  # (n_t, len(key_ix))
    for e_i in range(len(eco_cats)):
        em = eco_ids == e_i
        clim_parts.append(X_std[:, em][:, :, key_ix[:4]].mean(axis=1))
    clim_stream = np.concatenate(clim_parts, axis=1).astype(np.float32)  # (n_t, C_clim)

    seq_len = 14
    t_tr = np.flatnonzero(tr_t & (np.arange(n_t) >= seq_len - 1))
    t_va = np.flatnonzero((years >= 2023) & (years <= 2024))
    t_te = np.flatnonzero(years >= 2025)
    return {
        "X_std": X_std, "Y_all": Y_all, "cloud_2d": cloud_2d, "fresh_2d": fresh_2d,
        "clim_stream": clim_stream, "eco_ids": eco_ids, "n_eco": len(eco_cats),
        "focus_eco_g": focus_eco_g, "r_raw": r_raw, "c_raw": c_raw,
        "lats": lats, "lons": lons, "elev_g": elev_g, "forest_g": forest_g,
        "t_tr": t_tr, "t_va": t_va, "t_te": t_te, "seq_len": seq_len,
        "n_t": n_t, "n_g": n_g, "n_f": len(num_cols),
    }


@app.function(image=_IMG, gpu="L4", cpu=8.0, memory=32768, timeout=2400, volumes={VOL_MOUNT: vol})
def train_televit_vn_lite() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score
    from torch.utils.data import DataLoader, Dataset

    t0 = time.time()
    d = _load_v3_panel()
    X_std, Y_all, cloud_2d, fresh_2d = d["X_std"], d["Y_all"], d["cloud_2d"], d["fresh_2d"]
    clim_stream = d["clim_stream"]
    n_g, n_f, n_eco, seq_len = d["n_g"], d["n_f"], d["n_eco"], d["seq_len"]
    lats, lons, r_raw, c_raw, eco_ids = d["lats"], d["lons"], d["r_raw"], d["c_raw"], d["eco_ids"]

    # Static spatial geometry tensors on (460, 460)
    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    dist_mat = (np.sqrt(dlat ** 2 + dlon ** 2) / 5.0).astype(np.float32)

    dr = np.abs(r_raw[:, None] - r_raw[None, :])
    dc = np.abs(c_raw[:, None] - c_raw[None, :])
    adj_1hop = (np.maximum(dr, dc) == 1).astype(np.float32)

    same_eco = (eco_ids[:, None] == eco_ids[None, :]).astype(np.float32)
    np.fill_diagonal(same_eco, 0.0)

    E_agg = np.zeros((n_eco, n_g), dtype=np.float32)
    for e_i in range(n_eco):
        m = eco_ids == e_i
        if np.any(m):
            E_agg[e_i, m] = 1.0 / float(m.sum())

    print(
        f"[TeleViT_VN_Lite] N={n_g}, eco={n_eco}, clim={seq_len} (total tokens={n_g + n_eco + seq_len}), "
        f"F={n_f}, C_clim={clim_stream.shape[1]}, 1hop_edges={int(adj_1hop.sum())}",
        flush=True,
    )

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
            keep_prob = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = x.new_empty(shape).bernoulli_(keep_prob)
            return x.div(keep_prob) * mask

    class TemporalDilatedBlock(nn.Module):
        def __init__(self, h_dim: int, dilation: int, dropout: float = 0.35) -> None:
            super().__init__()
            self.pad = 2 * dilation
            self.conv = nn.Conv1d(h_dim, h_dim, kernel_size=3, dilation=dilation)
            self.bn = nn.BatchNorm1d(h_dim)
            self.drop = nn.Dropout(dropout)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            # h: (B, L, N, H)
            b, l, n, dim = h.shape
            x = h.permute(0, 2, 3, 1).reshape(b * n, dim, l)
            y = self.drop(F.gelu(self.bn(self.conv(F.pad(x, (self.pad, 0))))))
            y = y.reshape(b, n, dim, l).permute(0, 3, 1, 2)
            return h + y

    class SpatialBiasedTransformerBlock(nn.Module):
        def __init__(self, d_model: int, nhead: int, dim_ff: int, n_local: int, dropout: float = 0.35, drop_path: float = 0.15) -> None:
            super().__init__()
            assert d_model % nhead == 0
            self.d_model = d_model
            self.nhead = nhead
            self.head_dim = d_model // nhead
            self.n_local = n_local
            self.attn_drop = dropout

            self.norm1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, d_model * 3)
            self.proj = nn.Linear(d_model, d_model)
            self.proj_drop = nn.Dropout(dropout)
            self.dp1 = DropPath(drop_path)

            # Learnable per-head spatial bias parameters for the (460 x 460) cell-cell quadrant
            self.alpha_h = nn.Parameter(torch.zeros(1, nhead, 1, 1))
            self.beta_1hop_h = nn.Parameter(torch.full((1, nhead, 1, 1), 0.5))
            self.beta_eco_h = nn.Parameter(torch.full((1, nhead, 1, 1), 0.1))

            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, dim_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_ff, d_model),
                nn.Dropout(dropout),
            )
            self.dp2 = DropPath(drop_path)

        def forward(
            self,
            x: torch.Tensor,
            dist_m: torch.Tensor,
            adj_m: torch.Tensor,
            eco_m: torch.Tensor,
        ) -> torch.Tensor:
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

            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_bias,
                dropout_p=self.attn_drop if self.training else 0.0,
            )
            out = out.transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.dp1(self.proj_drop(self.proj(out)))
            x = x + self.dp2(self.ffn(self.norm2(x)))
            return x

    class TeleViTVNLite(nn.Module):
        def __init__(
            self,
            in_f: int,
            c_clim: int,
            n_local: int,
            n_eco: int,
            seq_len_: int,
            d_model: int = 96,
            nhead: int = 4,
            dim_ff: int = 192,
            n_layers: int = 3,
            dropout: float = 0.35,
            drop_path: float = 0.15,
        ) -> None:
            super().__init__()
            self.n_local = n_local
            self.eco_emb = nn.Embedding(n_eco, 8)
            self.in_proj = nn.Sequential(
                nn.Linear(in_f, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.tm1 = TemporalDilatedBlock(d_model, dilation=1, dropout=dropout)
            self.tm2 = TemporalDilatedBlock(d_model, dilation=2, dropout=dropout)
            self.tm4 = TemporalDilatedBlock(d_model, dilation=4, dropout=dropout)

            # Asymmetric 3-stream tokenizers
            self.loc_proj = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.eco_tok_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.tok_clim = nn.Sequential(
                nn.Linear(c_clim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.type_emb = nn.Parameter(torch.randn(3, d_model) * 0.02)
            self.pos_loc = nn.Parameter(torch.randn(1, n_local, d_model) * 0.02)
            self.pos_eco = nn.Parameter(torch.randn(1, n_eco, d_model) * 0.02)
            self.pos_clim = nn.Parameter(torch.randn(1, seq_len_, d_model) * 0.02)

            self.blocks = nn.ModuleList([
                SpatialBiasedTransformerBlock(d_model, nhead, dim_ff, n_local, dropout, drop_path)
                for _ in range(n_layers)
            ])
            self.norm_out = nn.LayerNorm(d_model)
            self.head = nn.Sequential(
                nn.Linear(d_model * 3 + 8, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 3),
            )

        def forward(
            self,
            x_seq: torch.Tensor,
            clim_seq: torch.Tensor,
            eco_t: torch.Tensor,
            e_agg: torch.Tensor,
            dist_m: torch.Tensor,
            adj_m: torch.Tensor,
            eco_m: torch.Tensor,
        ) -> torch.Tensor:
            B = x_seq.size(0)
            h = self.in_proj(x_seq)
            h = self.tm4(self.tm2(self.tm1(h)))
            h_last = h[:, -1]
            h_mean3 = h[:, -3:].mean(dim=1)

            t_loc_base = self.loc_proj(torch.cat([h_last, h_mean3], dim=-1))  # (B, 460, D)
            t_loc = t_loc_base + self.pos_loc + self.type_emb[0]

            e_pool = torch.einsum("en,bnd->bed", e_agg.to(t_loc_base.dtype), t_loc_base)
            t_eco = self.eco_tok_proj(e_pool) + self.pos_eco + self.type_emb[1]

            t_clm = self.tok_clim(clim_seq) + self.pos_clim + self.type_emb[2]

            tokens = torch.cat([t_loc, t_eco, t_clm], dim=1)  # (B, 480, D)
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
    focus_t = torch.from_numpy(d["focus_eco_g"]).to(device).view(1, n_g, 1)

    torch.manual_seed(42)
    np.random.seed(42)
    model = TeleViTVNLite(n_f, clim_stream.shape[1], n_g, n_eco, seq_len).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"[TeleViT_VN_Lite] n_params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=4e-2)
    epochs = 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    tr_dl = DataLoader(GridDS(d["t_tr"]), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(GridDS(d["t_va"]), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)
    te_dl = DataLoader(GridDS(d["t_te"]), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)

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
    history = []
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
        history.append({
            "ep": ep,
            "loss": round(tr_loss / max(n_step, 1), 5),
            "val_ap": [round(x, 5) for x in ap_all],
            "val_fr_ap": [round(x, 5) for x in ap_fr],
            "score": round(score, 5),
            "s": round(time.time() - te0, 1),
        })
        print(
            f"  [TeleViT-Lite ep={ep:02d}] loss={tr_loss/max(n_step,1):.5f} "
            f"val_ap={[round(x,4) for x in ap_all]} fr_ap={[round(x,4) for x in ap_fr]} "
            f"score={score:.5f} ({time.time()-te0:.1f}s)",
            flush=True,
        )
        if score > best_score:
            best_score, best_ep, stale = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 7:
                print(f"  [TeleViT-Lite] Early stop at ep={ep} (best ep={best_ep}, score={best_score:.5f})", flush=True)
                break

    model.load_state_dict(best_state)
    pv, _, _ = eval_dl(va_dl)
    pt, _, _ = eval_dl(te_dl)
    buf_npz, buf_pt = io.BytesIO(), io.BytesIO()
    np.savez_compressed(
        buf_npz,
        val_24h=pv[:, 0], val_48h=pv[:, 1], val_72h=pv[:, 2],
        test_24h=pt[:, 0], test_48h=pt[:, 1], test_72h=pt[:, 2],
    )
    torch.save({"state_dict": best_state, "best_ep": best_ep, "best_score": best_score, "n_params": n_params}, buf_pt)
    return {
        "name": "televit_vn_lite",
        "n_params": n_params,
        "npz_bytes": buf_npz.getvalue(),
        "pt_bytes": buf_pt.getvalue(),
        "history": history,
        "best_ep": best_ep,
        "best_score": round(best_score, 5),
        "elapsed_s": round(time.time() - t0, 1),
    }


@app.function(image=_IMG, gpu="L4", cpu=8.0, memory=32768, timeout=2400, volumes={VOL_MOUNT: vol})
def train_firecastnet_vn_lite() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score
    from torch.utils.data import DataLoader, Dataset

    t0 = time.time()
    d = _load_v3_panel()
    X_std, Y_all, cloud_2d, fresh_2d = d["X_std"], d["Y_all"], d["cloud_2d"], d["fresh_2d"]
    n_g, n_f, n_eco, seq_len = d["n_g"], d["n_f"], d["n_eco"], d["seq_len"]
    lats, lons, r_raw, c_raw = d["lats"], d["lons"], d["r_raw"], d["c_raw"]
    elev_g, forest_g = d["elev_g"], d["forest_g"]

    # Deterministic k-means helper (same as 03i)
    def _kmeans(pts: np.ndarray, k: int) -> np.ndarray:
        idx0 = int(np.argmax(pts[:, 0]))
        ctrs = [pts[idx0]]
        for _ in range(k - 1):
            d2 = np.min(np.stack([np.sum((pts - c) ** 2, axis=1) for c in ctrs], axis=1), axis=1)
            ctrs.append(pts[int(np.argmax(d2))])
        C = np.stack(ctrs, axis=0)
        for _ in range(40):
            lab = np.argmin(np.sum((pts[:, None, :] - C[None, :, :]) ** 2, axis=2), axis=1)
            nC = C.copy()
            for ci in range(k):
                if np.any(lab == ci):
                    nC[ci] = pts[lab == ci].mean(axis=0)
            if np.max(np.abs(nC - C)) < 1e-6:
                break
            C = nC
        return C.astype(np.float32)

    pts_g = np.column_stack([lats, lons]).astype(np.float32)
    M_hub = 24
    pts_h = _kmeans(pts_g, M_hub)
    pts_mm = np.vstack([pts_g, pts_h])
    N_mm = n_g + M_hub

    # g2h (24, 460): inverse-distance weighted pooling from each cell's 2-NN hubs (row-normalized)
    d2_gh = np.sum((pts_g[:, None, :] - pts_h[None, :, :]) ** 2, axis=2)
    g2h = np.zeros((M_hub, n_g), dtype=np.float32)
    nn_gh = np.argsort(d2_gh, axis=1)[:, :2]
    for i in range(n_g):
        wt = 1.0 / (d2_gh[i, nn_gh[i]] + 0.05)
        wt /= wt.sum()
        for hj, wv in zip(nn_gh[i], wt):
            g2h[int(hj), i] += float(wv)
    for hj in range(M_hub):
        s = float(g2h[hj].sum())
        if s > 1e-6:
            g2h[hj] /= s
        else:
            nearest_g = int(np.argmin(d2_gh[:, hj]))
            g2h[hj, nearest_g] = 1.0

    # Directed edge list:
    # 1. Fine <-> Fine 1-hop Queen-8 edges
    # 2. Fine <-> Hub bidirectional edges (2-NN per cell)
    # 3. Hub <-> Hub all-pairs edges (i != j)
    src_l, dst_l, is_hub_l, dz_l, fb_l = [], [], [], [], []

    for i in range(n_g):
        for j in range(n_g):
            if i != j and max(abs(int(r_raw[i]) - int(r_raw[j])), abs(int(c_raw[i]) - int(c_raw[j]))) == 1:
                src_l.append(i)
                dst_l.append(j)
                is_hub_l.append(0.0)
                dz_l.append(float(np.clip((elev_g[j] - elev_g[i]) / 500.0, -3.0, 3.0)))
                fb_l.append(float(min(forest_g[i], forest_g[j])))

    for i in range(n_g):
        for hj in nn_gh[i]:
            h_idx = n_g + int(hj)
            src_l.extend([i, h_idx])
            dst_l.extend([h_idx, i])
            is_hub_l.extend([1.0, 1.0])
            dz_l.extend([0.0, 0.0])
            fb_l.extend([0.0, 0.0])

    for i in range(M_hub):
        for j in range(M_hub):
            if i != j:
                src_l.append(n_g + i)
                dst_l.append(n_g + j)
                is_hub_l.append(1.0)
                dz_l.append(0.0)
                fb_l.append(0.0)

    e_src = np.array(src_l, dtype=np.int64)
    e_dst = np.array(dst_l, dtype=np.int64)
    e_dlat = pts_mm[e_dst, 0] - pts_mm[e_src, 0]
    e_dlon = pts_mm[e_dst, 1] - pts_mm[e_src, 1]
    e_dist = np.sqrt(e_dlat ** 2 + e_dlon ** 2)
    e_attr = np.stack(
        [
            e_dlat / 5.0,
            e_dlon / 5.0,
            e_dist / 5.0,
            np.array(dz_l, dtype=np.float32),
            np.array(fb_l, dtype=np.float32),
            np.array(is_hub_l, dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    n_ff = int(np.sum(np.array(is_hub_l) == 0.0))
    print(
        f"[FireCastNet_VN_Lite] Nodes={n_g}+{M_hub} hubs={N_mm} | "
        f"edges={len(e_src)} (fine-fine={n_ff}, hub={len(e_src)-n_ff}) | F={n_f}",
        flush=True,
    )

    class GridDS(Dataset):
        def __init__(self, t_indices: np.ndarray) -> None:
            self.t_indices = t_indices

        def __len__(self) -> int:
            return len(self.t_indices)

        def __getitem__(self, idx: int):
            ti = int(self.t_indices[idx])
            return X_std[ti - seq_len + 1 : ti + 1], Y_all[ti], cloud_2d[ti], fresh_2d[ti]

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = x.new_empty(shape).bernoulli_(keep_prob)
            return x.div(keep_prob) * mask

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
            y = y.reshape(b, n, dim, l).permute(0, 3, 1, 2)
            return h + y

    class GraphCastMPBlock(nn.Module):
        def __init__(self, h_dim: int, dropout: float = 0.35, drop_path: float = 0.10) -> None:
            super().__init__()
            self.edge_mlp = nn.Sequential(
                nn.Linear(h_dim * 3, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h_dim, h_dim),
            )
            self.node_mlp = nn.Sequential(
                nn.Linear(h_dim * 2, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h_dim, h_dim),
            )
            self.e_norm = nn.LayerNorm(h_dim)
            self.n_norm = nn.LayerNorm(h_dim)
            self.dp_e = DropPath(drop_path)
            self.dp_n = DropPath(drop_path)

        def forward(
            self,
            v: torch.Tensor,
            e: torch.Tensor,
            src: torch.Tensor,
            dst: torch.Tensor,
            deg: torch.Tensor,
        ):
            e_upd = self.e_norm(e + self.dp_e(self.edge_mlp(torch.cat([e, v[:, src, :], v[:, dst, :]], dim=-1))))
            agg = torch.zeros(v.shape, dtype=e_upd.dtype, device=v.device)
            agg.index_add_(1, dst, e_upd)
            agg = (agg / deg.to(e_upd.dtype)).to(v.dtype)
            v_upd = self.n_norm(v + self.dp_n(self.node_mlp(torch.cat([v, agg], dim=-1))))
            return v_upd, e_upd

    class FireCastNetVNLite(nn.Module):
        def __init__(
            self,
            in_f: int,
            n_eco: int,
            m_hub: int = 24,
            h_dim: int = 80,
            n_mp: int = 2,
            dropout: float = 0.35,
            drop_path: float = 0.10,
        ) -> None:
            super().__init__()
            self.eco_emb = nn.Embedding(n_eco, 8)
            self.in_proj = nn.Sequential(
                nn.Linear(in_f, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.tm1 = TemporalDilatedBlock(h_dim, dilation=1, dropout=dropout)
            self.tm2 = TemporalDilatedBlock(h_dim, dilation=2, dropout=dropout)
            self.tm4 = TemporalDilatedBlock(h_dim, dilation=4, dropout=dropout)

            self.fine_proj = nn.Sequential(
                nn.Linear(h_dim * 2, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
            )
            self.hub_proj = nn.Sequential(
                nn.Linear(h_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
            )
            self.hub_pos = nn.Parameter(torch.randn(1, m_hub, h_dim) * 0.02)
            self.edge_init = nn.Sequential(
                nn.Linear(6, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
            )
            self.mp_blocks = nn.ModuleList([
                GraphCastMPBlock(h_dim, dropout=dropout, drop_path=drop_path)
                for _ in range(n_mp)
            ])
            self.head = nn.Sequential(
                nn.Linear(h_dim * 3 + 8, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h_dim, 3),
            )

        def forward(
            self,
            x_seq: torch.Tensor,
            g2h_t: torch.Tensor,
            src_t: torch.Tensor,
            dst_t: torch.Tensor,
            deg_t: torch.Tensor,
            ea_t: torch.Tensor,
            eco_t: torch.Tensor,
        ) -> torch.Tensor:
            B, _, N, _ = x_seq.shape
            h = self.in_proj(x_seq)
            h = self.tm4(self.tm2(self.tm1(h)))
            h_last = h[:, -1]
            h_mean3 = h[:, -3:].mean(dim=1)

            v_fine = self.fine_proj(torch.cat([h_last, h_mean3], dim=-1))
            v_hub = self.hub_proj(torch.einsum("hn,bnd->bhd", g2h_t.to(v_fine.dtype), v_fine)) + self.hub_pos.to(v_fine.dtype)

            v_mm = torch.cat([v_fine, v_hub], dim=1)
            e_mm = self.edge_init(ea_t).unsqueeze(0).expand(B, -1, -1).to(v_mm.dtype)
            for blk in self.mp_blocks:
                v_mm, e_mm = blk(v_mm, e_mm, src_t, dst_t, deg_t)

            v_out = v_mm[:, :N, :]
            eb = self.eco_emb(eco_t).unsqueeze(0).expand(B, -1, -1)
            return self.head(torch.cat([v_out, h_last, h_mean3, eb], dim=-1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g2h_t = torch.from_numpy(g2h).to(device)
    src_t = torch.from_numpy(e_src).to(device)
    dst_t = torch.from_numpy(e_dst).to(device)
    deg_t = torch.bincount(dst_t, minlength=N_mm).clamp(min=1).float().view(1, -1, 1)
    ea_t = torch.from_numpy(e_attr).to(device)
    eco_t = torch.from_numpy(d["eco_ids"]).to(device)
    focus_t = torch.from_numpy(d["focus_eco_g"]).to(device).view(1, n_g, 1)

    torch.manual_seed(42)
    np.random.seed(42)
    model = FireCastNetVNLite(n_f, n_eco, m_hub=M_hub, h_dim=80, n_mp=2, dropout=0.35, drop_path=0.10).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"[FireCastNet_VN_Lite] n_params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=4e-2)
    epochs = 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    tr_dl = DataLoader(GridDS(d["t_tr"]), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(GridDS(d["t_va"]), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)
    te_dl = DataLoader(GridDS(d["t_te"]), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)

    @torch.no_grad()
    def eval_dl(dl: DataLoader):
        model.eval()
        ps, ys, fs = [], [], []
        for xb, yb, _, fb in dl:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb, g2h_t, src_t, dst_t, deg_t, ea_t, eco_t)
            ps.append(torch.sigmoid(logits).float().cpu().numpy().reshape(-1, 3))
            ys.append(yb.numpy().reshape(-1, 3))
            fs.append(fb.numpy().reshape(-1))
        return np.concatenate(ps, axis=0), np.concatenate(ys, axis=0), np.concatenate(fs, axis=0)

    best_score, best_state, best_ep, stale = -1.0, None, 0, 0
    history = []
    for ep in range(1, epochs + 1):
        te0 = time.time()
        model.train()
        tr_loss, n_step = 0.0, 0
        for xb, yb, clb, fb in tr_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            clb = clb.to(device, non_blocking=True).unsqueeze(-1)
            fb = fb.to(device, non_blocking=True).unsqueeze(-1)
            w = torch.ones_like(yb)
            w = torch.where((yb == 0.0) & (clb == 1.0), torch.full_like(w, 0.75), w)
            w = torch.where((yb == 1.0) & (fb == 1.0), w * 1.20, w)
            w = w * (1.0 + 0.30 * focus_t)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb, g2h_t, src_t, dst_t, deg_t, ea_t, eco_t)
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
        history.append({
            "ep": ep,
            "loss": round(tr_loss / max(n_step, 1), 5),
            "val_ap": [round(x, 5) for x in ap_all],
            "val_fr_ap": [round(x, 5) for x in ap_fr],
            "score": round(score, 5),
            "s": round(time.time() - te0, 1),
        })
        print(
            f"  [FireCastNet-Lite ep={ep:02d}] loss={tr_loss/max(n_step,1):.5f} "
            f"val_ap={[round(x,4) for x in ap_all]} fr_ap={[round(x,4) for x in ap_fr]} "
            f"score={score:.5f} ({time.time()-te0:.1f}s)",
            flush=True,
        )
        if score > best_score:
            best_score, best_ep, stale = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 7:
                print(f"  [FireCastNet-Lite] Early stop at ep={ep} (best ep={best_ep}, score={best_score:.5f})", flush=True)
                break

    model.load_state_dict(best_state)
    pv, _, _ = eval_dl(va_dl)
    pt, _, _ = eval_dl(te_dl)
    buf_npz, buf_pt = io.BytesIO(), io.BytesIO()
    np.savez_compressed(
        buf_npz,
        val_24h=pv[:, 0], val_48h=pv[:, 1], val_72h=pv[:, 2],
        test_24h=pt[:, 0], test_48h=pt[:, 1], test_72h=pt[:, 2],
    )
    torch.save({"state_dict": best_state, "best_ep": best_ep, "best_score": best_score, "n_params": n_params}, buf_pt)
    return {
        "name": "firecastnet_vn_lite",
        "n_params": n_params,
        "npz_bytes": buf_npz.getvalue(),
        "pt_bytes": buf_pt.getvalue(),
        "history": history,
        "best_ep": best_ep,
        "best_score": round(best_score, 5),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with app.run():
        f1 = train_televit_vn_lite.spawn()
        f2 = train_firecastnet_vn_lite.spawn()
        for fut in (f1, f2):
            res = fut.get()
            nm = res["name"]
            (LOCAL_OUT_DIR / f"{nm}_preds.npz").write_bytes(res["npz_bytes"])
            (LOCAL_OUT_DIR / f"{nm}.pt").write_bytes(res["pt_bytes"])
            (LOCAL_OUT_DIR / f"{nm}_history.json").write_text(
                json.dumps(
                    {
                        "n_params": res["n_params"],
                        "best_ep": res["best_ep"],
                        "best_score": res["best_score"],
                        "elapsed_s": res["elapsed_s"],
                        "history": res["history"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"[SeasFire-Lite Modal] SAVED {nm} "
                f"(n_params={res['n_params']:,}, best_ep={res['best_ep']}, "
                f"val_score={res['best_score']}, {res['elapsed_s']}s)",
                flush=True,
            )
    print(f"[SeasFire-Lite Modal] ALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
