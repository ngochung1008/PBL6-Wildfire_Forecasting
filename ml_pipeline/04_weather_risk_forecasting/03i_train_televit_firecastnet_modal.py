"""Step 1 (SeasFire Architectures on Vietnam 0.25° Grid - Modal L4 GPU):
Trains 2 faithful adaptations of the SeasFire literature in parallel on the EXACT SAME
`/vol/weather_forecast_grid_features_v3.parquet` split, normalization, sequence length (L=14),
and weighted BCE loss as `WildfireSTGNN_v3`:

  1. `TeleViT_VN` (Prapas et al., ICCV-W 2023-2024):
     - Asymmetric 3-stream tokenization:
       (a) Local fine-scale 3D-Conv patch tokens (4x4 spatial, temporal 14->1), filtered to VN patches
       (b) Coarsened macro-region 3D-Conv tokens (16x16 spatial, 2 temporal chunks of 7d)
       (c) Daily regional+national climate-index tokens (temporal patch=1, 14 tokens, mirroring SeasFire OCIs)
     - 6-layer Pre-Norm Transformer Encoder (d_model=256, nhead=8, dim_ff=512, dropout=0.25)
     - Structure-preserving ConvTranspose2d decoder + local cell residual skip -> [24h, 48h, 72h]

  2. `FireCastNet_VN` (Scientific Reports 2024-2025):
     - 3D-Conv Cube Embedding Encoder (compacts (C, L=14, H, W) -> spatial latent cube)
     - Hierarchical Multi-Mesh GraphCast GNN Processor (Grid 460 -> Mesh M=64 <-> Top Hubs M_top=12 -> Grid 460)
       with 4 rounds of residual edge-node message passing
     - Mesh-to-Grid Decoder + 3D-Conv skip head -> [24h, 48h, 72h]

Isolated under `models/weather_risk_seasfire/` — never touches production / v2 / v3 / v4 / v4.5 / v5_fresh.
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

app = modal.App("wildfire-seasfire-televit-firecastnet")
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
    # Map 0.25 deg Vietnam cells onto padded 2D grid divisible by 16
    r_raw = np.round((lats.max() - lats) / 0.25).astype(np.int64)
    c_raw = np.round((lons - lons.min()) / 0.25).astype(np.int64)
    H_raw, W_raw = int(r_raw.max()) + 1, int(c_raw.max()) + 1
    H = ((H_raw + 15) // 16) * 16
    W = ((W_raw + 15) // 16) * 16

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
    key_names = [k for k in ("vpd_max_kpa", "fwi", "rain_mm", "ffmc", "vn_fire_1d", "eco_fire_1d", "eco_vpd_mean", "eco_fwi_mean", "sin_doy", "cos_doy", "t2m_max", "rh_min") if k in num_cols]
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
        "H": H, "W": W, "lats": lats, "lons": lons,
        "t_tr": t_tr, "t_va": t_va, "t_te": t_te, "seq_len": seq_len,
        "n_t": n_t, "n_g": n_g, "n_f": len(num_cols),
    }


@app.function(image=_IMG, gpu="L4", cpu=8.0, memory=32768, timeout=2400, volumes={VOL_MOUNT: vol})
def train_televit_vn() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score
    from torch.utils.data import DataLoader, Dataset

    t0 = time.time()
    d = _load_v3_panel()
    X_std, Y_all, cloud_2d, fresh_2d = d["X_std"], d["Y_all"], d["cloud_2d"], d["fresh_2d"]
    clim_stream = d["clim_stream"]
    H, W, n_g, n_f, seq_len = d["H"], d["W"], d["n_g"], d["n_f"], d["seq_len"]
    r_idx, c_idx = d["r_raw"], d["c_raw"]
    print(f"[TeleViT_VN] Grid ({H}x{W}), N={n_g}, F={n_f}, C_clim={clim_stream.shape[1]}, L={seq_len}", flush=True)

    # Identify active 4x4 spatial patches overlapping Vietnam cells
    valid_2d = np.zeros((H, W), dtype=np.float32)
    valid_2d[r_idx, c_idx] = 1.0
    pH, pW = H // 4, W // 4
    active_patch_flat = []
    for ph in range(pH):
        for pw in range(pW):
            if valid_2d[ph * 4 : (ph + 1) * 4, pw * 4 : (pw + 1) * 4].sum() > 0:
                active_patch_flat.append(ph * pW + pw)
    active_patch_ix = np.array(active_patch_flat, dtype=np.int64)
    print(f"[TeleViT_VN] Active 4x4 local tokens: {len(active_patch_ix)}/{pH*pW} | macro 16x16x2={(H//16)*(W//16)*2} | clim={seq_len}", flush=True)

    class GridDS(Dataset):
        def __init__(self, t_indices: np.ndarray) -> None:
            self.t_indices = t_indices

        def __len__(self) -> int:
            return len(self.t_indices)

        def __getitem__(self, idx: int):
            ti = int(self.t_indices[idx])
            return X_std[ti - seq_len + 1 : ti + 1], clim_stream[ti - seq_len + 1 : ti + 1], Y_all[ti], cloud_2d[ti], fresh_2d[ti]

    class TeleViTVN(nn.Module):
        def __init__(self, in_f: int, c_clim: int, n_eco: int, d_model: int = 256, nhead: int = 8, n_layers: int = 6, dropout: float = 0.25) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_local = len(active_patch_ix)
            self.n_macro = (H // 16) * (W // 16) * 2
            self.eco_emb = nn.Embedding(n_eco, 8)
            self.stem = nn.Sequential(nn.Linear(in_f, 64), nn.LayerNorm(64), nn.GELU())
            # Stream 1: Local fine-scale 3D-Conv tokenizer (4x4 spatial, temporal 14->1)
            self.tok_local = nn.Sequential(
                nn.Conv3d(64, d_model, kernel_size=(seq_len, 4, 4), stride=(seq_len, 4, 4)),
                nn.GELU(),
            )
            # Stream 2: Coarsened macro-region 3D-Conv tokenizer (16x16 spatial, 2x7d windows)
            self.tok_macro = nn.Sequential(
                nn.Conv3d(64, d_model, kernel_size=(7, 16, 16), stride=(7, 16, 16)),
                nn.GELU(),
            )
            # Stream 3: Temporal Climate-Index tokenizer (temporal patch = 1 -> 14 tokens, mirroring OCIs)
            self.tok_clim = nn.Sequential(
                nn.Linear(c_clim, d_model), nn.LayerNorm(d_model), nn.GELU(),
            )
            # Stream-type + learnable positional embeddings
            self.type_emb = nn.Parameter(torch.randn(3, d_model) * 0.02)
            self.pos_local = nn.Parameter(torch.randn(1, self.n_local, d_model) * 0.02)
            self.pos_macro = nn.Parameter(torch.randn(1, self.n_macro, d_model) * 0.02)
            self.pos_clim = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            self.norm_out = nn.LayerNorm(d_model)
            # Structure-preserving decoder back to 2D grid
            self.dec_up = nn.Sequential(
                nn.ConvTranspose2d(d_model, 96, kernel_size=4, stride=4),
                nn.GELU(),
            )
            # Local cell residual skip (preserves sharp cell-level fuel/ignition identity)
            self.cell_skip = nn.Sequential(
                nn.Linear(64 * 2 + 8, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(dropout * 0.5),
            )
            self.head = nn.Sequential(
                nn.Linear(96 + 96, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, 3),
            )

        def forward(self, x_seq: torch.Tensor, clim_seq: torch.Tensor, r_t: torch.Tensor, c_t: torch.Tensor, ap_t: torch.Tensor, eco_t: torch.Tensor) -> torch.Tensor:
            # x_seq: (B, L, N, F)
            B, L, N, _ = x_seq.shape
            h = self.stem(x_seq)  # (B, L, N, 64)
            # Scatter 460 cells onto 2D grid (B, 64, L, H, W)
            grid = torch.zeros((B, L, H, W, 64), dtype=h.dtype, device=h.device)
            grid[:, :, r_t, c_t, :] = h
            grid_cf = grid.permute(0, 4, 1, 2, 3)

            t_loc_full = self.tok_local(grid_cf).squeeze(2)  # (B, D, pH, pW)
            t_loc = t_loc_full.flatten(2).transpose(1, 2)[:, ap_t, :] + self.pos_local + self.type_emb[0]
            t_mac = self.tok_macro(grid_cf).flatten(2).transpose(1, 2) + self.pos_macro + self.type_emb[1]
            t_clm = self.tok_clim(clim_seq) + self.pos_clim + self.type_emb[2]

            tokens = torch.cat([t_loc, t_mac, t_clm], dim=1)
            z = self.norm_out(self.encoder(tokens))
            z_loc = z[:, : self.n_local, :]

            # Scatter active local patch tokens back onto (B, D, pH, pW)
            feat_map = torch.zeros((B, pH * pW, self.d_model), dtype=z_loc.dtype, device=z_loc.device)
            feat_map[:, ap_t, :] = z_loc
            feat_map = feat_map.transpose(1, 2).view(B, self.d_model, pH, pW)
            up = self.dec_up(feat_map)  # (B, 96, H, W)
            g_dec = up[:, :, r_t, c_t].transpose(1, 2)  # (B, N, 96)

            eb = self.eco_emb(eco_t).unsqueeze(0).expand(B, -1, -1)
            sk = self.cell_skip(torch.cat([h[:, -1], h[:, -3:].mean(dim=1), eb], dim=-1))
            return self.head(torch.cat([g_dec, sk], dim=-1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r_t = torch.from_numpy(r_idx).to(device)
    c_t = torch.from_numpy(c_idx).to(device)
    ap_t = torch.from_numpy(active_patch_ix).to(device)
    eco_t = torch.from_numpy(d["eco_ids"]).to(device)
    focus_t = torch.from_numpy(d["focus_eco_g"]).to(device).view(1, n_g, 1)

    torch.manual_seed(42)
    np.random.seed(42)
    model = TeleViTVN(n_f, clim_stream.shape[1], d["n_eco"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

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
                logits = model(xb, cb_s, r_t, c_t, ap_t, eco_t)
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
                logits = model(xb, cb_s, r_t, c_t, ap_t, eco_t)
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
        history.append({"ep": ep, "loss": round(tr_loss / max(n_step, 1), 5), "val_ap": [round(x, 5) for x in ap_all], "val_fr_ap": [round(x, 5) for x in ap_fr], "score": round(score, 5), "s": round(time.time() - te0, 1)})
        print(f"  [TeleViT ep={ep:02d}] loss={tr_loss/max(n_step,1):.5f} val_ap={[round(x,4) for x in ap_all]} fr_ap={[round(x,4) for x in ap_fr]} score={score:.5f} ({time.time()-te0:.1f}s)", flush=True)
        if score > best_score:
            best_score, best_ep, stale = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 7:
                print(f"  [TeleViT] Early stop at ep={ep} (best ep={best_ep}, score={best_score:.5f})", flush=True)
                break

    model.load_state_dict(best_state)
    pv, yv, _ = eval_dl(va_dl)
    pt, yt, _ = eval_dl(te_dl)
    buf_npz, buf_pt = io.BytesIO(), io.BytesIO()
    np.savez_compressed(buf_npz, val_24h=pv[:, 0], val_48h=pv[:, 1], val_72h=pv[:, 2], test_24h=pt[:, 0], test_48h=pt[:, 1], test_72h=pt[:, 2])
    torch.save({"state_dict": best_state, "best_ep": best_ep, "best_score": best_score}, buf_pt)
    return {"name": "televit_vn", "npz_bytes": buf_npz.getvalue(), "pt_bytes": buf_pt.getvalue(), "history": history, "best_ep": best_ep, "best_score": round(best_score, 5), "elapsed_s": round(time.time() - t0, 1)}


@app.function(image=_IMG, gpu="L4", cpu=8.0, memory=32768, timeout=2400, volumes={VOL_MOUNT: vol})
def train_firecastnet_vn() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score
    from torch.utils.data import DataLoader, Dataset

    t0 = time.time()
    d = _load_v3_panel()
    X_std, Y_all, cloud_2d, fresh_2d = d["X_std"], d["Y_all"], d["cloud_2d"], d["fresh_2d"]
    H, W, n_g, n_f, seq_len = d["H"], d["W"], d["n_g"], d["n_f"], d["seq_len"]
    r_idx, c_idx = d["r_raw"], d["c_raw"]
    lats, lons = d["lats"], d["lons"]

    # Build deterministic hierarchical Multi-Mesh (Grid 460 -> Mesh 64 <-> Top Hubs 12 -> Grid 460)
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
    M, M_top = 64, 12
    pts_m = _kmeans(pts_g, M)
    pts_top = _kmeans(pts_m, M_top)
    # All multi-mesh nodes = [0..M-1] local mesh + [M..M+M_top-1] macro hubs
    pts_mm = np.vstack([pts_m, pts_top])
    N_mm = M + M_top

    # Grid -> Mesh (3-NN) weighted matrix
    d2_gm = np.sum((pts_g[:, None, :] - pts_m[None, :, :]) ** 2, axis=2)
    g2m = np.zeros((M, n_g), dtype=np.float32)
    nn_gm = np.argpartition(d2_gm, kth=2, axis=1)[:, :3]
    for i in range(n_g):
        wt = 1.0 / (d2_gm[i, nn_gm[i]] + 0.05)
        wt /= wt.sum()
        for m_j, wv in zip(nn_gm[i], wt):
            g2m[m_j, i] += wv
    g2m = g2m / np.maximum(g2m.sum(axis=1, keepdims=True), 1e-6)

    # Mesh -> Grid (3-NN) weighted matrix
    m2g = np.zeros((n_g, M), dtype=np.float32)
    for i in range(n_g):
        wt = 1.0 / (d2_gm[i, nn_gm[i]] + 0.05)
        wt /= wt.sum()
        m2g[i, nn_gm[i]] = wt

    # Multi-mesh edge list: local mesh k-NN (k=6) + mesh<->hub (2-NN) + hub<->hub full (teleconnections!)
    src_l, dst_l = [], []
    d2_mm = np.sum((pts_m[:, None, :] - pts_m[None, :, :]) ** 2, axis=2)
    for i in range(M):
        nbs = np.argsort(d2_mm[i])[1:7]
        for j in nbs:
            src_l.append(i); dst_l.append(int(j))
    d2_mh = np.sum((pts_m[:, None, :] - pts_top[None, :, :]) ** 2, axis=2)
    for i in range(M):
        hbs = np.argsort(d2_mh[i])[:2]
        for hj in hbs:
            src_l.extend([i, M + int(hj)]); dst_l.extend([M + int(hj), i])
    for i in range(M_top):
        for j in range(M_top):
            if i != j:
                src_l.append(M + i); dst_l.append(M + j)
    e_src = np.array(src_l, dtype=np.int64)
    e_dst = np.array(dst_l, dtype=np.int64)
    # Static relative edge attributes (dlat, dlon, dist, is_hub_edge)
    e_dlat = pts_mm[e_dst, 0] - pts_mm[e_src, 0]
    e_dlon = pts_mm[e_dst, 1] - pts_mm[e_src, 1]
    e_dist = np.sqrt(e_dlat ** 2 + e_dlon ** 2)
    e_hub = ((e_src >= M) | (e_dst >= M)).astype(np.float32)
    e_attr = np.stack([e_dlat / 5.0, e_dlon / 5.0, e_dist / 5.0, e_hub], axis=1).astype(np.float32)
    print(f"[FireCastNet_VN] Grid={n_g} -> Mesh={M}+{M_top} hubs | edges={len(e_src)}", flush=True)

    class GridDS(Dataset):
        def __init__(self, t_indices: np.ndarray) -> None:
            self.t_indices = t_indices

        def __len__(self) -> int:
            return len(self.t_indices)

        def __getitem__(self, idx: int):
            ti = int(self.t_indices[idx])
            return X_std[ti - seq_len + 1 : ti + 1], Y_all[ti], cloud_2d[ti], fresh_2d[ti]

    class GraphCastMPBlock(nn.Module):
        def __init__(self, h_dim: int, dropout: float = 0.25) -> None:
            super().__init__()
            self.edge_mlp = nn.Sequential(
                nn.Linear(h_dim * 3, h_dim), nn.LayerNorm(h_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(h_dim, h_dim),
            )
            self.node_mlp = nn.Sequential(
                nn.Linear(h_dim * 2, h_dim), nn.LayerNorm(h_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(h_dim, h_dim),
            )
            self.n_norm = nn.LayerNorm(h_dim)
            self.e_norm = nn.LayerNorm(h_dim)

        def forward(self, v: torch.Tensor, e: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
            # v: (B, N_mm, D), e: (B, E, D)
            e_upd = self.e_norm(e + self.edge_mlp(torch.cat([e, v[:, src, :], v[:, dst, :]], dim=-1)))
            agg = torch.zeros(v.shape, dtype=e_upd.dtype, device=v.device)
            agg.index_add_(1, dst, e_upd)
            # Normalize by simple degree scaling for numerical stability
            deg = torch.bincount(dst, minlength=v.size(1)).clamp(min=1).to(e_upd.dtype).view(1, -1, 1)
            agg = (agg / deg).to(v.dtype)
            v_upd = self.n_norm(v + self.node_mlp(torch.cat([v, agg], dim=-1)))
            return v_upd, e_upd

    class FireCastNetVN(nn.Module):
        def __init__(self, in_f: int, n_eco: int, h_dim: int = 128, n_mp: int = 4, dropout: float = 0.25) -> None:
            super().__init__()
            self.eco_emb = nn.Embedding(n_eco, 8)
            self.in_stem = nn.Sequential(nn.Linear(in_f, 64), nn.LayerNorm(64), nn.GELU())
            # 1. 3D-Conv Cube Embedding Encoder (compacts temporal depth 14->1 + local 3D context)
            self.cube_enc = nn.Sequential(
                nn.Conv3d(64, 96, kernel_size=(5, 3, 3), stride=(2, 1, 1), padding=(2, 1, 1)),
                nn.GELU(),
                nn.Conv3d(96, h_dim, kernel_size=(7, 3, 3), stride=(7, 1, 1), padding=(0, 1, 1)),
                nn.GELU(),
            )
            self.hub_init = nn.Parameter(torch.randn(1, M_top, h_dim) * 0.02)
            self.edge_init = nn.Sequential(nn.Linear(4, h_dim), nn.LayerNorm(h_dim), nn.GELU())
            # 2. Multi-Mesh GraphCast GNN Processor
            self.mp_blocks = nn.ModuleList([GraphCastMPBlock(h_dim, dropout) for _ in range(n_mp)])
            # 3. Mesh-to-Grid Decoder + 3D-Conv Skip Head
            self.head = nn.Sequential(
                nn.Linear(h_dim * 2 + 64 + 8, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h_dim, 3),
            )

        def forward(self, x_seq: torch.Tensor, r_t: torch.Tensor, c_t: torch.Tensor, g2m_t: torch.Tensor, m2g_t: torch.Tensor, src_t: torch.Tensor, dst_t: torch.Tensor, ea_t: torch.Tensor, eco_t: torch.Tensor) -> torch.Tensor:
            B, L, N, _ = x_seq.shape
            h = self.in_stem(x_seq)  # (B, L, N, 64)
            grid = torch.zeros((B, L, H, W, 64), dtype=h.dtype, device=h.device)
            grid[:, :, r_t, c_t, :] = h
            cube = self.cube_enc(grid.permute(0, 4, 1, 2, 3)).squeeze(2)  # (B, h_dim, H, W)
            g_lat = cube[:, :, r_t, c_t].transpose(1, 2)  # (B, N, h_dim)

            # Grid -> Mesh -> Multi-Mesh (concat macro hubs)
            m_loc = torch.einsum("mn,bnd->bmd", g2m_t, g_lat)
            v_mm = torch.cat([m_loc, self.hub_init.expand(B, -1, -1).to(m_loc.dtype)], dim=1)
            e_mm = self.edge_init(ea_t).unsqueeze(0).expand(B, -1, -1).to(m_loc.dtype)
            for blk in self.mp_blocks:
                v_mm, e_mm = blk(v_mm, e_mm, src_t, dst_t)

            # Mesh -> Grid + skip
            g_dec = torch.einsum("nm,bmd->bnd", m2g_t, v_mm[:, :M, :])
            eb = self.eco_emb(eco_t).unsqueeze(0).expand(B, -1, -1)
            return self.head(torch.cat([g_dec, g_lat, h[:, -1], eb], dim=-1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r_t = torch.from_numpy(r_idx).to(device)
    c_t = torch.from_numpy(c_idx).to(device)
    g2m_t = torch.from_numpy(g2m).to(device)
    m2g_t = torch.from_numpy(m2g).to(device)
    src_t = torch.from_numpy(e_src).to(device)
    dst_t = torch.from_numpy(e_dst).to(device)
    ea_t = torch.from_numpy(e_attr).to(device)
    eco_t = torch.from_numpy(d["eco_ids"]).to(device)
    focus_t = torch.from_numpy(d["focus_eco_g"]).to(device).view(1, n_g, 1)

    torch.manual_seed(42)
    np.random.seed(42)
    model = FireCastNetVN(n_f, d["n_eco"], h_dim=128, n_mp=4, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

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
                logits = model(xb, r_t, c_t, g2m_t, m2g_t, src_t, dst_t, ea_t, eco_t)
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
                logits = model(xb, r_t, c_t, g2m_t, m2g_t, src_t, dst_t, ea_t, eco_t)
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
        history.append({"ep": ep, "loss": round(tr_loss / max(n_step, 1), 5), "val_ap": [round(x, 5) for x in ap_all], "val_fr_ap": [round(x, 5) for x in ap_fr], "score": round(score, 5), "s": round(time.time() - te0, 1)})
        print(f"  [FireCastNet ep={ep:02d}] loss={tr_loss/max(n_step,1):.5f} val_ap={[round(x,4) for x in ap_all]} fr_ap={[round(x,4) for x in ap_fr]} score={score:.5f} ({time.time()-te0:.1f}s)", flush=True)
        if score > best_score:
            best_score, best_ep, stale = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 7:
                print(f"  [FireCastNet] Early stop at ep={ep} (best ep={best_ep}, score={best_score:.5f})", flush=True)
                break

    model.load_state_dict(best_state)
    pv, yv, _ = eval_dl(va_dl)
    pt, yt, _ = eval_dl(te_dl)
    buf_npz, buf_pt = io.BytesIO(), io.BytesIO()
    np.savez_compressed(buf_npz, val_24h=pv[:, 0], val_48h=pv[:, 1], val_72h=pv[:, 2], test_24h=pt[:, 0], test_48h=pt[:, 1], test_72h=pt[:, 2])
    torch.save({"state_dict": best_state, "best_ep": best_ep, "best_score": best_score}, buf_pt)
    return {"name": "firecastnet_vn", "npz_bytes": buf_npz.getvalue(), "pt_bytes": buf_pt.getvalue(), "history": history, "best_ep": best_ep, "best_score": round(best_score, 5), "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with app.run():
        f1 = train_televit_vn.spawn()
        f2 = train_firecastnet_vn.spawn()
        for fut in (f1, f2):
            res = fut.get()
            nm = res["name"]
            (LOCAL_OUT_DIR / f"{nm}_preds.npz").write_bytes(res["npz_bytes"])
            (LOCAL_OUT_DIR / f"{nm}.pt").write_bytes(res["pt_bytes"])
            (LOCAL_OUT_DIR / f"{nm}_history.json").write_text(json.dumps({"best_ep": res["best_ep"], "best_score": res["best_score"], "elapsed_s": res["elapsed_s"], "history": res["history"]}, indent=2), encoding="utf-8")
            print(f"[SeasFire Modal] SAVED {nm} (best_ep={res['best_ep']}, val_score={res['best_score']}, {res['elapsed_s']}s)", flush=True)
    print(f"[SeasFire Modal] ALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
