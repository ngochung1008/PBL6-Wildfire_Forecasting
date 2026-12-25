"""Grid 0.1° v8 — paper-inspired networks X1-X4 + multi-task U-Net 1b on Modal GPU
(plan: reports/GRID010_V8_PAPER_METHODS_PLAN.md). A copy of 33_g010_arch_zoo_modal.py (left untouched: E9 depends on it)
with these additions; everything else (inputs, folds, simulated forecasts, targets, early stopping) is identical.
  m2c   X1  u1 + per-cell diagonal linear recurrence (S4D/LRU-style real decays, time scales 1..2L days, 2 gated
            layers; cost linear in the window, idea of LinU-Mamba / linear attention applied to the time axis) over the
            last L days of the 16 SEQ_CH channels (+ a valid-day flag); option :L60 (default L30)
  gnn   X2  directed graph of the 2,793 land cells (8 neighbours; FireGraphNet-style edge features: direction, wind at
            the source projected on the edge, elevation and tree-cover difference, coast flag) + a 1/4-resolution
            coarse mesh (FireCastNet-style), GINE layers 2 fine -> 2 coarse -> 2 fine
  wcab  X3  u1 + one window-attention block (7x7, 4 heads) at 1/2 resolution whose logits get
            lambda * W_ij (window-mean wind direction, arXiv 2609.17763 Eq. 1) + gamma * S_ij (window-mean Sobel elevation
            gradient, Eq. 2-3) + a relative-position bias; lambda, gamma and the residual gate start at 0 (= u1)
  :nowind  X4  zero every wind input (wind_max, wind13, u13, v13, upw_ff_1d, upw_ff_3d and the simulated forecast wind)
  :lr  LR  long-range outlook (FireCastNet-style, arXiv 2502.01550): one head per 8-day target block j in LR_LEADS
            (days t0+8(j-1)+1 .. t0+8j, ~1 week .. ~6 months); no forecast channels (none exists at these leads), the 3
            day-climatology channels become one block-mean clim_ff channel per lead; a block is a training target only
            when it lies inside the train period; tune AP = mean over leads on blocks inside the tune period.
            tune_p / eval_p hold every head and start 8*max(LR_LEADS) days before the period (blocks inside it).
  mt    1b  u1 with 9 auxiliary heads per window: FRP >= 5 MW (BCE 0.3), both S-NPP and NOAA-20 saw it (BCE 0.3), LU point
            count (Poisson, 0.1); targets from data/v5/unet/aux_targets_v8.npz (built locally from the FIRMS store with
            script 18's training-time rules; checked against y_lu) + X_day ff_cnt_1d
Output: data/05_multimodal_fusion/g010/runs_v8/<spec>_<fold>.pkl (+ .pt); wcab also stores its learned lambda / gamma.
Run:  env/Scripts/python.exe -m modal run ml_pipeline/06_grid010/48_g010_v8_zoo_modal.py --runs m2c,gnn --folds B

Inherited from script 33:
Run spec  "<arch>[:fs1|fs2][:tol][:ob][:cm][:nowind][:L<n>][:s<seed>]"   e.g.  unet  m1:fs1  m2a:tol  unet:ob  unet:cm:s2
  arch  unet  exact copy of u1 (BatchNorm double-conv U-Net, widths 64/128/256)               -> P0 reproduction check
        m1    ResSE-ASPP U-Net: residual blocks + GroupNorm + land-masked SE (with season) + ASPP (rates 1,2,4,8 + masked
              global pool) at 1/4 resolution + dilated refine (1,2,4) at full resolution
        m1s   m1 with SPPF (YOLO/Darknet spatial pyramid pooling, max-pool 5 x3) instead of ASPP
        m1c   m1 + CBAM spatial attention (land-masked) in every block
        m2a   u1 + per-cell causal TCN over the last 30 days of 16 raw daily channels (dilations 1,2,4,8)
        m2b   u1 + per-cell temporal transformer (2 pre-LN encoder layers = BertLayer-style) over the same 30 days
        m3    TransUNet-VN: ConvNeXt (depthwise 7x7) encoder + 3 transformer layers over the 1/4-resolution tokens
              (land-only key mask, lat/lon sinusoidal + region embedding, season token) + U-Net decoder
        m4    u1 + wind/terrain-conditioned deformable conv (torchvision deform_conv2d) before the head
        m5    SegFormer-lite: overlapped patch embeds (stride 2), efficient attention with spatial reduction and
              land-masked keys, Mix-FFN, all-MLP decoder + a full-resolution skip
  fs1   drop input channels: MODIS vegetation/LST + the zero-gain features (34_g010_v5u_error_review.py)
  fs2   fs1 + drop ENSO (oni_asof)
  tol   + 3 auxiliary heads trained on the 3x3-tolerant target (max-pool of the window label), weight 0.3
  ob    + 9 as-of channels from MODIS observability / lagged MCD64A1 burned area (37_g010_obs_burn_features.py)
  cm    loss ignores NEGATIVE cells whose target days were all cloudy at the Aqua 13:30 overpass (clear share < 0.25)
Output (inherited format): tune/eval probabilities [t0, 3, N] (+ tolerant heads), history, parameter count.
"""

from __future__ import annotations

import io
import json
import pickle
import time
from pathlib import Path

import modal
import numpy as np

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path(__file__).resolve().parent
LOCAL = ROOT / "data" / "v5" / "unet"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v8"
VOL_NAME = "wildfire-g010-data"
REMOTE = "/vol/unet_v5"
REMOTE_V7 = "/vol/v7"
REMOTE_V8 = "/vol/v8"
AUX_LOCAL = LOCAL / "aux_targets_v8.npz"
WIND_DAY = ["wind_max", "wind13", "u13", "v13", "upw_ff_1d", "upw_ff_3d"]
FILES = ["X_day.npy", "nwp_truth.npy", "X_static.npy", "clim_ff.npy", "y_lu.npy", "valid.npy", "raster.npz", "pools.npz", "meta.json"]
FOLDS = {
    "A": {"train": ("2012-03-01", "2021-12-31"), "tune": ("2022-01-01", "2022-12-31"), "eval": ("2023-01-01", "2023-12-31")},
    "B": {"train": ("2012-03-01", "2022-12-31"), "tune": ("2023-01-01", "2023-12-31"), "eval": ("2024-01-01", "2024-12-31")},
    "F5": {"train": ("2012-03-01", "2025-12-31"), "tune": ("2026-01-01", "2026-07-31"), "eval": ("2026-10-23", "2026-12-10")},
    "T": {"train": ("2012-03-01", "2023-12-31"), "tune": ("2024-01-01", "2024-12-31"), "eval": ("2025-01-01", "2026-12-10")},
}
DROP_FS1_DAY = ["ndvi", "ndmi", "lst", "ndvi_anom", "ndmi_anom", "lst_anom", "vi_age", "nb2_agro_7d", "nb2_ff_7d", "nb_below_ff_3d",
                "wild_7d", "dry_days", "ep_len_last"]
DROP_FS1_STATIC = ["road_dist_km"]
DROP_FS2_DAY = ["oni_asof"]
SEQ_CH = ["ff_cnt_1d", "vall_cnt_1d", "modis_cnt_1d", "n_viirs", "nb1_ff_1d", "t_max", "rh_min", "vpd13", "wind_max", "rain24",
          "srad", "swvl1", "ffmc", "isi", "u13", "v13"]
SEQ_LEN = 30
LR_BLOCK, LR_LEADS = 8, [1, 2, 4, 8, 12, 24]

app = modal.App("wildfire-g010-v8-zoo")
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
IMG = (modal.Image.debian_slim(python_version="3.12")
       .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy<2.2", "scikit-learn==1.5.2")
       .env({"PYTHONUNBUFFERED": "1"}))


def parse(spec: str) -> dict:
    parts = spec.split(":")
    o = {"spec": spec, "arch": parts[0], "fs": 0, "tol": False, "ob": False, "cm": False, "nowind": False, "L": SEQ_LEN, "seed": 1, "lr": False}
    if o["arch"] not in ("unet", "m1", "m1s", "m1c", "m2a", "m2b", "m2c", "m3", "m4", "m5", "gnn", "wcab", "mt"):
        raise ValueError(f"bad arch in {spec}")
    for p in parts[1:]:
        if p in ("fs1", "fs2"):
            o["fs"] = int(p[2])
        elif p in ("tol", "ob", "cm", "nowind", "lr"):
            o[p] = True
        elif p.startswith("L") and p[1:].isdigit():
            o["L"] = int(p[1:])
        elif p.startswith("s") and p[1:].isdigit():
            o["seed"] = int(p[1:])
        else:
            raise ValueError(f"bad option {p} in {spec}")
    if o["arch"] == "mt" and o["tol"]:
        raise ValueError("mt and tol are not combined")
    return o


@app.function(gpu="T4", image=IMG, volumes={"/vol": VOL}, timeout=80 * 60, memory=8192)
def train_run(spec: str, fold: str, epochs: int = 30, smoke: bool = False, state: bytes | None = None) -> bytes:
    """train one net (state=None), or predict-only: load the stored weights `state` (a .pt of this script or of 33) and
    score the fold's TRAIN period (in-sample scores; simulated forecasts drawn as for tune/eval, seed 0)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from sklearn.metrics import average_precision_score as ap

    o = parse(spec)
    t_all = time.time()
    torch.manual_seed(o["seed"])
    np.random.seed(o["seed"])
    dev = torch.device("cuda")
    log = lambda m: print(f"[{spec} {fold} {time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    d = Path(REMOTE)
    meta = json.loads((d / "meta.json").read_text())
    dates = np.array(meta["dates"], dtype="datetime64[D]")
    T = len(dates)
    X = torch.from_numpy(np.load(d / "X_day.npy")).to(dev)            # [T, C, N] fp16
    NWP = torch.from_numpy(np.load(d / "nwp_truth.npy")).to(dev)
    CL = torch.from_numpy(np.load(d / "clim_ff.npy")).to(dev).float()
    Y = torch.from_numpy(np.load(d / "y_lu.npy")).to(dev)
    V = torch.from_numpy(np.load(d / "valid.npy")).to(dev)
    ST = torch.from_numpy(np.load(d / "X_static.npy")).to(dev)
    rz = np.load(d / "raster.npz")
    H0, W0 = int(rz["shape"][0]), int(rz["shape"][1])
    H, W = (H0 + 3) // 4 * 4, (W0 + 3) // 4 * 4
    pix = torch.from_numpy(rz["i"] * W + rz["j"]).long().to(dev)
    region = torch.from_numpy(rz["region"].astype(np.int64)).to(dev)
    C, N = X.shape[1], X.shape[2]
    pz = np.load(d / "pools.npz")
    pools = {k: torch.from_numpy(pz[k]).to(dev) for k in pz.files}
    rain_edges = torch.tensor(meta["rain_bins"], device=dev)
    names = meta["day_names"]
    snames = meta["static_names"]
    nwp_ch = [names.index(v) for v in meta["nwp_vars"]]
    log1p = set(meta["log1p"])
    month = torch.from_numpy((dates.astype("datetime64[M]").astype(int) % 12 + 1)).to(dev)
    dry_m = torch.zeros(13, dtype=torch.bool, device=dev)
    dry_m[meta["dry_months"]] = True
    doy = torch.from_numpy((dates - dates.astype("datetime64[Y]")).astype(int)).float().to(dev)
    idx = lambda s: int(np.searchsorted(dates, np.datetime64(s)))  # noqa: E731
    F = FOLDS[fold]
    tr_a, tr_b = max(idx(F["train"][0]) - 1, 0), idx(F["train"][1]) - 3
    LRL = LR_LEADS if o["lr"] else None
    if LRL:  # t0 whose first block ends by the train end; later blocks are masked per lead (lim_train)
        tr_b = idx(F["train"][1]) - LR_BLOCK + 1
    lim_train = idx(F["train"][1]) + 1
    LR_BACK = LR_BLOCK * max(LRL) if LRL else 0
    # ---- options: feature set, extra channels, cloud mask
    drop_day = (DROP_FS1_DAY if o["fs"] >= 1 else []) + (DROP_FS2_DAY if o["fs"] >= 2 else [])
    keep_day = torch.tensor([i for i, n in enumerate(names) if n not in drop_day], device=dev)
    keep_st = torch.tensor([i for i, n in enumerate(snames) if not (o["fs"] >= 1 and n in DROP_FS1_STATIC)], device=dev)
    XO = torch.from_numpy(np.load(Path(REMOTE_V7) / "X_ob.npy")).to(dev) if o["ob"] else None  # [T, 9, N] fp16 (NaN = no data)
    CLR = torch.from_numpy(np.load(Path(REMOTE_V7) / "clear_aqua.npy").astype(np.float32)).to(dev) if o["cm"] else None
    seq_ch = torch.tensor([names.index(n) for n in SEQ_CH], device=dev)
    L = o["L"]
    wmask = torch.ones(1, C, 1, device=dev)  # X4: zero the wind inputs
    if o["nowind"]:
        for n_ in WIND_DAY:
            wmask[0, names.index(n_)] = 0
    i_wfc = meta["nwp_vars"].index("wind_max")
    AUXT = None
    if o["arch"] == "mt":
        az = np.load(Path(REMOTE_V8) / "aux_targets_v8.npz")
        AUXT = {k_: torch.from_numpy(az[k_]).to(dev) for k_ in ("frp5", "both")}
    i_ff = names.index("ff_cnt_1d")

    # ---- normalisation on train days
    sub = torch.arange(tr_a, tr_b, 7, device=dev)
    xs = X[sub].float()
    mu = xs.mean(dim=(0, 2), keepdim=True)[0]
    sd = xs.std(dim=(0, 2), keepdim=True)[0].clamp_min(1e-3)
    del xs
    st = (ST - ST.mean(1, keepdim=True)) / ST.std(1, keepdim=True).clamp_min(1e-3)
    st = st[keep_st]
    cl_mu, cl_sd = CL[sub].mean(), CL[sub].std().clamp_min(1e-6)
    if XO is not None:
        xo = XO[sub].float()
        o_mu = torch.nanmean(xo, dim=(0, 2), keepdim=True)[0]
        o_sd = torch.sqrt(torch.nanmean((xo - o_mu) ** 2, dim=(0, 2), keepdim=True)[0]).clamp_min(1e-3)
        del xo
    land2d = torch.zeros(1, 1, H * W, device=dev)
    land2d[0, 0, pix] = 1
    land2d = land2d.view(1, 1, H, W)

    def forecast(t0, gen):
        out = []
        for j in (1, 2, 3):
            tj = (t0 + j).clamp_max(T - 1)
            tru = NWP[tj].float()
            rb = torch.bucketize(tru[:, 4], rain_edges, right=True)
            dry = dry_m[month[tj]].long()[:, None].expand_as(rb)
            res = torch.zeros_like(tru)
            for dv in (0, 1):
                for b in range(len(meta["rain_bins"]) + 1):
                    m = (dry == dv) & (rb == b)
                    n = int(m.sum())
                    if n == 0:
                        continue
                    pool = pools.get(f"g_{j}_{dv}_{b}")
                    if pool is None or len(pool) < 20:
                        pool = pools[f"f_{j}"]
                    pick = torch.randint(0, len(pool), (n,), device=dev, generator=gen)
                    res.permute(0, 2, 1)[m] = pool[pick]
            fc = tru + res
            fc[:, 1] = fc[:, 1].clamp(1, 100)
            fc[:, 2] = fc[:, 2].clamp_min(0)
            fc[:, 3] = fc[:, 3].clamp_min(0)
            fc[:, 4] = res[:, 4].clamp_min(0)
            fc[:, 5] = fc[:, 5].clamp(0, 40)
            for q, ch in enumerate(nwp_ch):
                v = fc[:, q]
                if names[ch] in log1p:
                    v = torch.log1p(v)
                fc[:, q] = (v - mu[ch]) / sd[ch]
            if o["nowind"]:
                fc[:, i_wfc] = 0
            out.append(fc)
        return torch.cat(out, 1)

    def to_img(feats):  # [B, c, N] -> [B, c, H, W]
        B = feats.shape[0]
        img = torch.zeros(B, feats.shape[1], H * W, device=dev)
        img[:, :, pix] = feats
        return img.view(B, -1, H, W)

    def blocks(t0, j):  # [B, 8] day indices of target block j
        return t0[:, None] + torch.arange(LR_BLOCK * (j - 1) + 1, LR_BLOCK * j + 1, device=dev)[None]

    def batch(t0, gen, lim=None):
        B = len(t0)
        x = (((X[t0].float() - mu) / sd) * wmask)[:, keep_day]
        if LRL:
            cl = torch.stack([(CL[blocks(t0, j).clamp_max(T - 1)].mean(1) - cl_mu) / cl_sd for j in LRL], 1)
        else:
            cl = torch.stack([(CL[(t0 + j).clamp_max(T - 1)] - cl_mu) / cl_sd for j in (1, 2, 3)], 1)
        dd = doy[(t0 + 1).clamp_max(T - 1)] / 365.25 * 2 * np.pi
        season = torch.stack([torch.sin(dd), torch.cos(dd)], 1)
        cal = season[:, :, None].expand(B, 2, N)
        parts = [x] + ([] if LRL else [forecast(t0, gen)]) + [cl, st[None].expand(B, -1, -1), cal, torch.ones(B, 1, N, device=dev)]
        if XO is not None:
            parts.append(torch.nan_to_num((XO[t0].float() - o_mu) / o_sd, nan=0.0))
        img = to_img(torch.cat(parts, 1))
        seq = None
        if o["arch"] in ("m2a", "m2b", "m2c"):
            tt = (t0[:, None] - torch.arange(L - 1, -1, -1, device=dev)[None]).clamp_min(0)  # [B, L] oldest .. t0
            xs_ = X[tt.reshape(-1)][:, seq_ch].float()  # [B*L, 16, N]
            xs_ = (xs_ - mu[seq_ch]) / sd[seq_ch] * wmask[:, seq_ch]
            seq = xs_.view(B, L, len(SEQ_CH), N)
            seq_valid = V[tt]  # [B, L]
            seq = (seq, seq_valid)
        if LRL:  # one target per 8-day block; a block counts only when all its days are labelled and before lim
            ys, ms = [], []
            for j in LRL:
                dj = blocks(t0, j)
                inside = (dj < (T if lim is None else min(lim, T))).all(1)
                djc = dj.clamp_max(T - 1)
                ys.append(Y[djc].float().amax(1))
                ms.append((V[djc].all(1) & inside)[:, None].expand(B, N).float())
            return img, torch.stack(ys, 1), torch.stack(ms, 1), season, seq
        ys, ms, vks = [], [], []
        for k in (1, 2, 3):
            yk = torch.zeros(B, N, device=dev)
            vk = torch.ones(B, dtype=torch.bool, device=dev)
            cloudy = torch.ones(B, N, dtype=torch.bool, device=dev)
            for j in range(1, k + 1):
                tj = (t0 + j).clamp_max(T - 1)
                yk = torch.maximum(yk, Y[tj].float())
                vk &= V[tj] & (t0 + j < T)
                if CLR is not None:
                    cloudy &= torch.nan_to_num(CLR[tj], nan=1.0) < 0.25
            m = vk[:, None].expand(B, N).float()
            if CLR is not None:
                m = m * (~(cloudy & (yk < 0.5))).float()
            ys.append(yk)
            ms.append(m)
            vks.append(vk[:, None].expand(B, N).float())
        Ys, Ms = torch.stack(ys, 1), torch.stack(ms, 1)
        if AUXT is not None:  # 1b targets: FRP >= 5 MW (any day), both sensors (any day), LU point count (sum) per window
            ex = []
            for key in ("frp5", "both"):
                for k in (1, 2, 3):
                    z = torch.zeros(B, N, device=dev)
                    for j in range(1, k + 1):
                        z = torch.maximum(z, AUXT[key][(t0 + j).clamp_max(T - 1)].float())
                    ex.append(z)
            for k in (1, 2, 3):
                z = torch.zeros(B, N, device=dev)
                for j in range(1, k + 1):
                    z = z + torch.round(torch.expm1(X[(t0 + j).clamp_max(T - 1), i_ff].float()))
                ex.append(z)
            Ys = torch.cat([Ys, torch.stack(ex, 1)], 1)
            Ms = torch.cat([Ms, torch.stack(vks * 3, 1)], 1)
        if o["tol"]:
            r = torch.zeros(B, 3, H * W, device=dev)
            r[:, :, pix] = Ys
            yt = Fn.max_pool2d(r.view(B, 3, H, W), 3, stride=1, padding=1).view(B, 3, H * W)[:, :, pix]
            Ys = torch.cat([Ys, yt], 1)
            Ms = torch.cat([Ms, torch.stack(vks, 1)], 1)
        return img, Ys, Ms, season, seq

    # ------------------------------------------------------------------ building blocks
    def dc_block(i, o_):  # u1's double conv (BatchNorm)
        return nn.Sequential(nn.Conv2d(i, o_, 3, padding=1), nn.BatchNorm2d(o_), nn.GELU(), nn.Conv2d(o_, o_, 3, padding=1), nn.BatchNorm2d(o_), nn.GELU())

    def masked_mean(x, msk):  # x [B,C,h,w], msk [1,1,h,w]
        return (x * msk).sum((2, 3)) / msk.sum((2, 3)).clamp_min(1)

    def land_at(h, w):
        return (Fn.adaptive_max_pool2d(land2d, (h, w)) > 0).float()

    class SE(nn.Module):
        def __init__(self, c, r=8):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(c + 2, max(c // r, 8)), nn.GELU(), nn.Linear(max(c // r, 8), c), nn.Sigmoid())

        def forward(self, x, season):
            msk = land_at(x.shape[2], x.shape[3])
            z = torch.cat([masked_mean(x, msk), season], 1)
            return x * self.fc(z)[:, :, None, None]

    class SpatialAtt(nn.Module):  # CBAM spatial part, land-masked
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 1, 7, padding=3)

        def forward(self, x):
            msk = land_at(x.shape[2], x.shape[3])
            a = torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
            return x * (a * msk + (1 - msk))

    class ResSE(nn.Module):
        def __init__(self, i, o_, dil=1, cbam=False, p_drop=0.05):
            super().__init__()
            self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o_, 3, padding=dil, dilation=dil)
            self.n2, self.c2 = nn.GroupNorm(8, o_), nn.Conv2d(o_, o_, 3, padding=dil, dilation=dil)
            self.se = SE(o_)
            self.sa = SpatialAtt() if cbam else None
            self.skip = nn.Conv2d(i, o_, 1) if i != o_ else nn.Identity()
            self.drop = nn.Dropout2d(p_drop)

        def forward(self, x, season):
            h = self.c1(Fn.gelu(self.n1(x)))
            h = self.c2(self.drop(Fn.gelu(self.n2(h))))
            h = self.se(h, season)
            if self.sa is not None:
                h = self.sa(h)
            return self.skip(x) + h

    class ASPP(nn.Module):
        def __init__(self, c, b=64, rates=(1, 2, 4, 8)):
            super().__init__()
            self.br = nn.ModuleList([nn.Sequential(nn.Conv2d(c, b, 1 if r == 1 else 3, padding=0 if r == 1 else r, dilation=r), nn.GroupNorm(8, b), nn.GELU())
                                     for r in rates])
            self.gp = nn.Sequential(nn.Linear(c, b), nn.GELU())
            self.proj = nn.Sequential(nn.Conv2d(b * (len(rates) + 1), c, 1), nn.GroupNorm(8, c), nn.GELU())

        def forward(self, x):
            msk = land_at(x.shape[2], x.shape[3])
            g = self.gp(masked_mean(x, msk))[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
            return x + self.proj(torch.cat([b(x) for b in self.br] + [g], 1))

    class SPPF(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.cv1 = nn.Conv2d(c, c // 2, 1)
            self.cv2 = nn.Sequential(nn.Conv2d(c * 2, c, 1), nn.GroupNorm(8, c), nn.GELU())

        def forward(self, x):
            msk = land_at(x.shape[2], x.shape[3])
            y = [self.cv1(x)]
            for _ in range(3):
                z = y[-1] * msk - 1e4 * (1 - msk)
                y.append(Fn.max_pool2d(z, 5, stride=1, padding=2) * msk)
            return x + self.cv2(torch.cat(y, 1))

    class UNet(nn.Module):  # == u1
        def __init__(self, cin, nout, w=64, extra=None):
            super().__init__()
            self.e1, self.e2, self.e3 = dc_block(cin, w), dc_block(w, 2 * w), dc_block(2 * w, 4 * w)
            self.drop = nn.Dropout2d(0.1)
            self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2), dc_block(4 * w, 2 * w)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2), dc_block(2 * w, w)
            self.extra = extra
            self.head = nn.Conv2d(w, nout, 1)

        def forward(self, x, season=None, aux=None):
            a = self.e1(x)
            b = self.e2(Fn.max_pool2d(a, 2))
            c = self.drop(self.e3(Fn.max_pool2d(b, 2)))
            b = self.d2(torch.cat([self.u2(c), b], 1))
            a = self.d1(torch.cat([self.u1(b), a], 1))
            if self.extra is not None:
                a = self.extra(a, aux)
            return self.head(a)

    class M1(nn.Module):
        def __init__(self, cin, nout, w=48, ctx="aspp", cbam=False):
            super().__init__()
            self.stem = nn.Conv2d(cin, w, 3, padding=1)
            self.e1 = nn.ModuleList([ResSE(w, w, cbam=cbam), ResSE(w, w, cbam=cbam)])
            self.e2 = nn.ModuleList([ResSE(w, 2 * w, cbam=cbam), ResSE(2 * w, 2 * w, cbam=cbam)])
            self.e3 = nn.ModuleList([ResSE(2 * w, 4 * w, cbam=cbam), ResSE(4 * w, 4 * w, cbam=cbam)])
            self.ctx = ASPP(4 * w) if ctx == "aspp" else SPPF(4 * w)
            self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2), ResSE(4 * w, 2 * w, cbam=cbam)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2), ResSE(2 * w, w, cbam=cbam)
            self.refine = nn.ModuleList([ResSE(w, w, dil=r) for r in (1, 2, 4)])
            self.head = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, nout, 1))

        def forward(self, x, season, aux=None):
            a = self.stem(x)
            for blk in self.e1:
                a = blk(a, season)
            b = Fn.max_pool2d(a, 2)
            for blk in self.e2:
                b = blk(b, season)
            c = Fn.max_pool2d(b, 2)
            for blk in self.e3:
                c = blk(c, season)
            c = self.ctx(c)
            b = self.d2(torch.cat([self.u2(c), b], 1), season)
            a = self.d1(torch.cat([self.u1(b), a], 1), season)
            for blk in self.refine:
                a = blk(a, season)
            return self.head(a)

    class TCN(nn.Module):
        def __init__(self, cin, hid=32, out=32):
            super().__init__()
            self.layers = nn.ModuleList()
            c = cin
            for dl in (1, 2, 4, 8):
                self.layers.append(nn.Conv1d(c, hid, 3, dilation=dl))
                c = hid
            self.proj = nn.Linear(hid, out)

        def forward(self, s, valid):  # s [M, L, c]
            h = s.transpose(1, 2)
            for i, lyr in enumerate(self.layers):
                dl = lyr.dilation[0]
                h2 = Fn.gelu(lyr(Fn.pad(h, (2 * dl, 0))))
                h = h2 + h if (i > 0) else h2
            return self.proj(h[:, :, -1])

    class TempTF(nn.Module):  # BertLayer-style encoder over the days of one cell
        def __init__(self, cin, d=48, out=32, L=SEQ_LEN):
            super().__init__()
            self.inp = nn.Linear(cin, d)
            self.pos = nn.Parameter(torch.zeros(1, L + 1, d))
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True), 2)
            self.proj = nn.Linear(d, out)

        def forward(self, s, valid):  # s [M, L, c], valid [M, L]
            M = s.shape[0]
            h = torch.cat([self.cls.expand(M, -1, -1), self.inp(s)], 1) + self.pos
            pad = torch.cat([torch.zeros(M, 1, dtype=torch.bool, device=s.device), ~valid], 1)
            return self.proj(self.enc(h, src_key_padding_mask=pad)[:, 0])

    class SSMEnc(nn.Module):  # v8 X1 (m2c): diagonal linear recurrence over the days of one cell, cost linear in L
        def __init__(self, cin, d=64, out=32, L=30, n_layers=2):
            super().__init__()
            self.inp = nn.Linear(cin + 1, d)
            self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
            self.bs = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
            self.gs = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
            self.os_ = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
            tau = torch.logspace(0, float(np.log10(2 * L)), d)  # time scales 1 .. 2L days
            self.nus = nn.ParameterList([nn.Parameter(torch.log(torch.expm1(1.0 / tau))) for _ in range(n_layers)])  # softplus(nu) = 1/tau
            self.proj = nn.Linear(2 * d, out)

        def forward(self, s, valid):  # s [M, L, c], valid [M, L]; runs under the fp16 autocast (fp32 here was memory-bound on a T4)
            v = valid.to(s.dtype)[..., None]
            h = self.inp(torch.cat([s * v, v], -1))
            tt = torch.arange(h.shape[1], device=h.device, dtype=torch.float32)
            lag = tt[:, None] - tt[None, :]  # t - s
            causal = (lag >= 0).float()
            for nrm, b_, g_, o_, nu in zip(self.norms, self.bs, self.gs, self.os_, self.nus):
                z = nrm(h)
                r = Fn.softplus(nu.float())  # per-channel decay rate: a = exp(-r) in (0, 1)
                u = b_(z) * (1 - torch.exp(-r)).to(z.dtype)  # unit gain for a constant input
                # st_t = a * st_{t-1} + u_t  ==  sum_{s<=t} a^(t-s) u_s : a causal convolution, one batched matmul (no python loop)
                kern = (torch.exp(-r[:, None, None] * lag.clamp_min(0)[None]) * causal[None]).to(u.dtype)  # [d, L, L]
                y = torch.einsum("dts,msd->mtd", kern, u)
                h = h + o_(Fn.gelu(y) * torch.sigmoid(g_(z)))
            return self.proj(torch.cat([h[:, -1], h.mean(1)], -1))

    class SeqWrap(nn.Module):  # u1 + temporal per-cell encoder concatenated to the input
        def __init__(self, cin, nout, kind):
            super().__init__()
            self.enc = {"tcn": lambda: TCN(len(SEQ_CH)), "tf": lambda: TempTF(len(SEQ_CH)),
                        "ssm": lambda: SSMEnc(len(SEQ_CH), d=32, L=L)}[kind]()
            self.net = UNet(cin + 32, nout)

        def forward(self, x, season, aux=None):
            (s, valid) = aux
            B, L, c, n = s.shape
            ss = s.permute(0, 3, 1, 2).reshape(B * n, L, c)
            vv = valid[:, None, :].expand(B, n, L).reshape(B * n, L)
            e = self.enc(ss, vv).view(B, n, -1).transpose(1, 2)
            return self.net(torch.cat([x, to_img(e.to(x.dtype))], 1))

    class LN2d(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.ln = nn.LayerNorm(c)

        def forward(self, x):
            return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    class CNX(nn.Module):  # ConvNeXt block (depthwise 7x7 = MobileNet-style separable conv with a large kernel)
        def __init__(self, c, p_drop=0.05):
            super().__init__()
            self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
            self.ln = nn.LayerNorm(c)
            self.pw1, self.pw2 = nn.Linear(c, 4 * c), nn.Linear(4 * c, c)
            self.gamma = nn.Parameter(1e-2 * torch.ones(c))
            self.p = p_drop

        def forward(self, x):
            h = self.dw(x).permute(0, 2, 3, 1)
            h = self.pw2(Fn.gelu(self.pw1(self.ln(h)))) * self.gamma
            h = h.permute(0, 3, 1, 2)
            if self.training and self.p > 0:
                keep = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) > self.p).float() / (1 - self.p)
                h = h * keep
            return x + h

    class M3(nn.Module):
        def __init__(self, cin, nout, w=(64, 128, 192), n_tf=3):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(cin, w[0], 3, padding=1), LN2d(w[0]))
            self.s1 = nn.Sequential(CNX(w[0]))
            self.dn1 = nn.Sequential(LN2d(w[0]), nn.Conv2d(w[0], w[1], 2, stride=2))
            self.s2 = nn.Sequential(CNX(w[1]), CNX(w[1]))
            self.dn2 = nn.Sequential(LN2d(w[1]), nn.Conv2d(w[1], w[2], 2, stride=2))
            self.s3 = nn.Sequential(CNX(w[2]), CNX(w[2]))
            dm = w[2]
            self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, 4, 2 * dm, dropout=0.1, batch_first=True, norm_first=True), n_tf)
            h4, w4 = H // 4, W // 4
            ii, jj = torch.meshgrid(torch.arange(h4, device=dev), torch.arange(w4, device=dev), indexing="ij")
            freqs = torch.tensor([1, 2, 4, 8, 16], device=dev).float()
            pe = []
            for v, n_ in ((ii.float() / h4, None), (jj.float() / w4, None)):
                for f in freqs:
                    pe += [torch.sin(np.pi * f * v), torch.cos(np.pi * f * v)]
            self.register_buffer("pe", torch.stack(pe, -1).view(1, h4 * w4, -1))
            self.pe_proj = nn.Linear(self.pe.shape[-1], dm)
            # region of every 1/4-resolution token (majority of its land cells; 8 = no land)
            rr = torch.full((H * W,), 8, dtype=torch.long, device=dev)
            rr[pix] = region
            rr = rr.view(H, W)[::1, ::1]
            tok_reg = torch.full((h4 * w4,), 8, dtype=torch.long, device=dev)
            blocks = rr.view(h4, 4, w4, 4).permute(0, 2, 1, 3).reshape(h4 * w4, 16)
            for t in range(h4 * w4):
                v = blocks[t][blocks[t] < 8]
                if len(v):
                    tok_reg[t] = torch.mode(v).values
            self.register_buffer("tok_reg", tok_reg)
            self.reg_emb = nn.Embedding(9, dm)
            self.season = nn.Linear(2, dm)
            self.register_buffer("kpm", torch.cat([torch.zeros(1, dtype=torch.bool, device=dev), (land_at(h4, w4).view(-1) < 0.5)]))
            self.up2, self.d2 = nn.ConvTranspose2d(w[2], w[1], 2, stride=2), nn.Sequential(nn.Conv2d(2 * w[1], w[1], 1), CNX(w[1]))
            self.up1, self.d1 = nn.ConvTranspose2d(w[1], w[0], 2, stride=2), nn.Sequential(nn.Conv2d(2 * w[0], w[0], 1), CNX(w[0]))
            self.head = nn.Sequential(LN2d(w[0]), nn.Conv2d(w[0], nout, 1))

        def forward(self, x, season, aux=None):
            a = self.s1(self.stem(x))
            b = self.s2(self.dn1(a))
            c = self.s3(self.dn2(b))
            B, dm, h4, w4 = c.shape
            tok = c.flatten(2).transpose(1, 2) + self.pe_proj(self.pe) + self.reg_emb(self.tok_reg)[None]
            tok = torch.cat([self.season(season)[:, None], tok], 1)
            with torch.autocast("cuda", enabled=False):
                tok = self.tf(tok.float(), src_key_padding_mask=self.kpm[None].expand(B, -1))
            c = c + tok[:, 1:].transpose(1, 2).reshape(B, dm, h4, w4).to(c.dtype)
            b = self.d2(torch.cat([self.up2(c), b], 1))
            a = self.d1(torch.cat([self.up1(b), a], 1))
            return self.head(a)

    class WindDCN(nn.Module):
        def __init__(self, c, aux_c):
            super().__init__()
            from torchvision.ops import deform_conv2d  # noqa: F401
            self.off = nn.Conv2d(c + aux_c, 18, 3, padding=1)
            nn.init.zeros_(self.off.weight)
            nn.init.zeros_(self.off.bias)
            self.weight = nn.Parameter(torch.empty(c, c, 3, 3))
            nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            self.norm = nn.GroupNorm(8, c)

        def forward(self, a, aux):
            from torchvision.ops import deform_conv2d
            with torch.autocast("cuda", enabled=False):
                a32 = a.float()
                off = self.off(torch.cat([a32, aux.float()], 1))
                h = deform_conv2d(a32, off, self.weight, padding=(1, 1))
            return a + Fn.gelu(self.norm(h)).to(a.dtype)

    class EffAttn(nn.Module):
        def __init__(self, d, heads, sr):
            super().__init__()
            self.h, self.sr = heads, sr
            self.q, self.kv, self.proj = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
            self.red = nn.Conv2d(d, d, sr, stride=sr) if sr > 1 else None
            self.ln = nn.LayerNorm(d)

        def forward(self, x, hh, ww):
            B, n, d = x.shape
            q = self.q(x).view(B, n, self.h, d // self.h).transpose(1, 2)
            if self.red is not None:
                k_in = self.red(Fn.pad(x.transpose(1, 2).reshape(B, d, hh, ww), (0, (-ww) % self.sr, 0, (-hh) % self.sr)))
                kh, kw = k_in.shape[2], k_in.shape[3]
                k_in = self.ln(k_in.flatten(2).transpose(1, 2))
            else:
                kh, kw, k_in = hh, ww, x
            kv = self.kv(k_in).view(B, -1, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            km = (Fn.adaptive_max_pool2d(land_at(hh, ww), (kh, kw)) > 0).view(1, 1, 1, -1)
            out = Fn.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=km)
            return self.proj(out.transpose(1, 2).reshape(B, n, d))

    class MixFFN(nn.Module):
        def __init__(self, d, r=4):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d, r * d), nn.Linear(r * d, d)
            self.dw = nn.Conv2d(r * d, r * d, 3, padding=1, groups=r * d)

        def forward(self, x, hh, ww):
            B, n, _ = x.shape
            h = self.fc1(x)
            h = self.dw(h.transpose(1, 2).reshape(B, -1, hh, ww)).flatten(2).transpose(1, 2)
            return self.fc2(Fn.gelu(h))

    class SFBlock(nn.Module):
        def __init__(self, d, heads, sr):
            super().__init__()
            self.n1, self.att, self.n2, self.ffn = nn.LayerNorm(d), EffAttn(d, heads, sr), nn.LayerNorm(d), MixFFN(d)

        def forward(self, x, hh, ww):
            x = x + self.att(self.n1(x), hh, ww)
            return x + self.ffn(self.n2(x), hh, ww)

    class M5(nn.Module):
        def __init__(self, cin, nout, dims=(32, 64, 160, 256), heads=(1, 2, 5, 8), srs=(8, 4, 2, 1), dec=128):
            super().__init__()
            self.embeds = nn.ModuleList()
            self.blocks = nn.ModuleList()
            self.norms = nn.ModuleList()
            c = cin
            for i, dm in enumerate(dims):
                self.embeds.append(nn.Sequential(nn.Conv2d(c, dm, 7 if i == 0 else 3, stride=2, padding=3 if i == 0 else 1), LN2d(dm)))
                self.blocks.append(nn.ModuleList([SFBlock(dm, heads[i], srs[i]) for _ in range(2)]))
                self.norms.append(nn.LayerNorm(dm))
                c = dm
            self.lin = nn.ModuleList([nn.Conv2d(dm, dec, 1) for dm in dims])
            self.fuse = nn.Sequential(nn.Conv2d(4 * dec, dec, 1), nn.GroupNorm(8, dec), nn.GELU())
            self.skip = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
            self.out = nn.Sequential(nn.Conv2d(dec + 32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, nout, 1))

        def forward(self, x, season, aux=None):
            feats, h = [], x
            with torch.autocast("cuda", enabled=False):
                h = h.float()
                for emb, blks, nrm in zip(self.embeds, self.blocks, self.norms):
                    h = emb(h)
                    B, dm, hh, ww = h.shape
                    t = h.flatten(2).transpose(1, 2)
                    for b in blks:
                        t = b(t, hh, ww)
                    h = nrm(t).transpose(1, 2).reshape(B, dm, hh, ww)
                    feats.append(h)
                s0 = feats[0].shape[2:]
                up = [Fn.interpolate(l(f), size=s0, mode="bilinear", align_corners=False) for l, f in zip(self.lin, feats)]
                z = Fn.interpolate(self.fuse(torch.cat(up, 1)), size=(H, W), mode="bilinear", align_corners=False)
                return self.out(torch.cat([z, self.skip(x.float())], 1))

    # ------------------------------------------------------------------ v8 X2: directed land graph + coarse mesh
    st_z = (ST - ST.mean(1, keepdim=True)) / ST.std(1, keepdim=True).clamp_min(1e-3)  # [S, N] standardised static

    def grid_edges(ii, jj, n, hh, ww):
        """directed 8-neighbour edges src -> dst on a grid of n nodes at (ii, jj); displacement src -> dst (east, north)"""
        lut = torch.full((hh + 2, ww + 2), -1, dtype=torch.long, device=dev)
        lut[ii + 1, jj + 1] = torch.arange(n, device=dev)
        src, dst, de, dn = [], [], [], []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                nb = lut[ii + 1 + di, jj + 1 + dj]
                m = nb >= 0
                src.append(nb[m])
                dst.append(torch.arange(n, device=dev)[m])
                de.append(torch.full((int(m.sum()),), float(-dj), device=dev))
                dn.append(torch.full((int(m.sum()),), float(di), device=dev))
        src, dst, de, dn = torch.cat(src), torch.cat(dst), torch.cat(de), torch.cat(dn)
        ln = torch.sqrt(de ** 2 + dn ** 2)
        deg = torch.bincount(dst, minlength=n).float().clamp_min(1)
        return src, dst, de / ln, dn / ln, ln, deg

    class GINE(nn.Module):
        def __init__(self, d, de_):
            super().__init__()
            self.e = nn.Linear(de_, d)
            self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.norm = nn.LayerNorm(d)
            self.eps = nn.Parameter(torch.zeros(1))

        def forward(self, h, src, dst, ef, deg):  # h [B, n, d], ef [B, E, de]
            msg = Fn.gelu(h[:, src] + self.e(ef))
            agg = torch.zeros_like(h).index_add_(1, dst, msg) / deg[None, :, None]
            return h + self.mlp(self.norm((1 + self.eps) * h + agg))

    class GNN(nn.Module):
        def __init__(self, cin, nout, d=96):
            super().__init__()
            ii, jj = torch.from_numpy(rz["i"]).long().to(dev), torch.from_numpy(rz["j"]).long().to(dev)
            s_, d_, de_, dn_, ln_, deg = grid_edges(ii, jj, N, H0, W0)
            for k_, v_ in (("src", s_), ("dst", d_), ("de", de_), ("dn", dn_), ("deg", deg)):
                self.register_buffer(k_, v_)
            el, tc, fr = st_z[snames.index("px_elev_mean")], st_z[snames.index("px_treecover2000")], st_z[snames.index("forest_ratio")]
            coast = (torch.bincount(d_, minlength=N) < 8).float()
            self.register_buffer("ef_st", torch.stack([de_, dn_, ln_ - 1, el[d_] - el[s_], (tc[d_] - tc[s_]).abs(), fr[s_], coast[d_]], -1))
            # coarse mesh: 4x4 blocks of the raster (land blocks only)
            ci, cj = ii // 4, jj // 4
            wc = (W0 + 3) // 4
            key = ci * wc + cj
            uk, cidx = torch.unique(key, return_inverse=True)
            nc = len(uk)
            self.register_buffer("cidx", cidx)
            self.register_buffer("ccount", torch.bincount(cidx, minlength=nc).float())
            cs, cd, cde, cdn, cln, cdeg = grid_edges(uk // wc, uk % wc, nc, (H0 + 3) // 4, wc)
            for k_, v_ in (("csrc", cs), ("cdst", cd), ("cde", cde), ("cdn", cdn), ("cdeg", cdeg)):
                self.register_buffer(k_, v_)
            self.register_buffer("cef_st", torch.stack([cde, cdn, cln - 1], -1))
            self.nc, self.d = nc, d
            self.enc = nn.Sequential(nn.Linear(cin, d), nn.GELU(), nn.Linear(d, d))
            self.season = nn.Linear(2, d)
            self.fine1 = nn.ModuleList([GINE(d, 9) for _ in range(2)])
            self.coarse = nn.ModuleList([GINE(d, 5) for _ in range(2)])
            self.up = nn.Linear(d, d)
            self.fine2 = nn.ModuleList([GINE(d, 9) for _ in range(2)])
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, nout))

        def forward(self, x, season, aux=None):  # x image [B, cin, H, W]; aux raw wind (u, v) at t0 [B, 2, N]
            with torch.autocast("cuda", enabled=False):
                B = x.shape[0]
                h = self.enc(x.float().view(B, x.shape[1], H * W)[:, :, pix].transpose(1, 2)) + self.season(season.float())[:, None]
                u, v = aux[:, 0].float(), aux[:, 1].float()
                wp = (u[:, self.src] * self.de + v[:, self.src] * self.dn) / 5.0  # wind at the source along the edge
                ef = torch.cat([self.ef_st[None].expand(B, -1, -1), wp[..., None], wp.abs()[..., None]], -1)
                for lyr in self.fine1:
                    h = lyr(h, self.src, self.dst, ef, self.deg)
                cnt = self.ccount[None, :, None]
                hc = torch.zeros(B, self.nc, self.d, device=x.device).index_add_(1, self.cidx, h) / cnt
                uc = torch.zeros(B, self.nc, device=x.device).index_add_(1, self.cidx, u) / cnt[..., 0]
                vc = torch.zeros(B, self.nc, device=x.device).index_add_(1, self.cidx, v) / cnt[..., 0]
                wc_ = (uc[:, self.csrc] * self.cde + vc[:, self.csrc] * self.cdn) / 5.0
                efc = torch.cat([self.cef_st[None].expand(B, -1, -1), wc_[..., None], wc_.abs()[..., None]], -1)
                for lyr in self.coarse:
                    hc = lyr(hc, self.csrc, self.cdst, efc, self.cdeg)
                h = h + self.up(hc[:, self.cidx])
                for lyr in self.fine2:
                    h = lyr(h, self.src, self.dst, ef, self.deg)
                out = self.head(h).transpose(1, 2)  # [B, nout, N]
            return to_img(out)

    # ------------------------------------------------------------------ v8 X3: window attention with wind / slope biases
    class WinAttn(nn.Module):
        def __init__(self, c, heads=4, win=7):
            super().__init__()
            self.h, self.win = heads, win
            self.norm1, self.norm2 = nn.LayerNorm(c), nn.LayerNorm(c)
            self.qkv, self.proj = nn.Linear(c, 3 * c), nn.Linear(c, c)
            self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
            self.rpb = nn.Parameter(torch.zeros(heads, (2 * win - 1) ** 2))
            self.lam = nn.Parameter(torch.zeros(heads))   # wind-bias weight (init 0, as in the paper)
            self.gam = nn.Parameter(torch.zeros(heads))   # slope-bias weight
            self.gate = nn.Parameter(torch.zeros(1))      # residual gate: the block starts as identity (= u1)
            r = torch.arange(win)
            yy, xx = torch.meshgrid(r, r, indexing="ij")
            yy, xx = yy.reshape(-1), xx.reshape(-1)
            drow, dcol = yy[None, :] - yy[:, None], xx[None, :] - xx[:, None]  # query i -> key j
            self.register_buffer("rp_idx", (drow + win - 1) * (2 * win - 1) + (dcol + win - 1))
            self.register_buffer("de", dcol.float() / (win // 2))    # east displacement
            self.register_buffer("dn", -drow.float() / (win // 2))   # north displacement (rows grow southwards)

        def forward(self, x, wind, grad, msk):  # x [B,c,h,w]; wind [B,2,h,w]; grad [1,2,h,w] (east, north); msk [1,1,h,w]
            B, c, h, w = x.shape
            ws = self.win
            ph, pw = (-h) % ws, (-w) % ws
            pad = lambda t: Fn.pad(t, (0, pw, 0, ph))  # noqa: E731
            hn, wn = (h + ph) // ws, (w + pw) // ws

            def win_(t):  # [b, C, Hp, Wp] -> [b*nW, ws*ws, C]
                b_, c_ = t.shape[:2]
                return t.reshape(b_, c_, hn, ws, wn, ws).permute(0, 2, 4, 3, 5, 1).reshape(b_ * hn * wn, ws * ws, c_)
            tok = win_(pad(x))
            mk = win_(pad(msk).expand(B, -1, -1, -1))[..., 0]
            cnt = mk.sum(1, keepdim=True).clamp_min(1)
            wv = (win_(pad(wind * msk)) * mk[..., None]).sum(1) / cnt
            un = wv / wv.norm(dim=-1, keepdim=True).clamp_min(1e-3)  # window-mean wind direction (unit)
            gv = (win_(pad(grad * msk).expand(B, -1, -1, -1)) * mk[..., None]).sum(1) / cnt  # window-mean elevation gradient
            Wb = self.de[None] * un[:, 0, None, None] + self.dn[None] * un[:, 1, None, None]  # Eq. 1: displacement along the wind
            Sb = self.de[None] * gv[:, 0, None, None] + self.dn[None] * gv[:, 1, None, None]  # Eq. 3: displacement uphill
            z = self.norm1(tok)
            q, k, v = self.qkv(z).view(-1, ws * ws, 3, self.h, c // self.h).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)) / (c // self.h) ** 0.5
            att = att + self.rpb[:, self.rp_idx][None] + self.lam[None, :, None, None] * Wb[:, None] + self.gam[None, :, None, None] * Sb[:, None]
            att = att - 1e4 * (1 - mk[:, None, None, :])  # sea keys
            o_ = (att.softmax(-1) @ v).transpose(1, 2).reshape(-1, ws * ws, c)
            tok = tok + self.proj(o_)
            tok = tok + self.mlp(self.norm2(tok))
            out = tok.view(B, hn, wn, ws, ws, c).permute(0, 5, 1, 3, 2, 4).reshape(B, c, hn * ws, wn * ws)[:, :, :h, :w]
            return x + self.gate * (out - x)

    class UNetWCAB(UNet):
        def __init__(self, cin, nout):
            super().__init__(cin, nout)
            self.att = WinAttn(128)
            el = to_img(st_z[snames.index("px_elev_mean")][None, None].float())  # [1, 1, H, W]
            lm = land2d
            el2 = Fn.avg_pool2d(el * lm, 2) / Fn.avg_pool2d(lm, 2).clamp_min(1e-6)
            sob = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev) / 8.0
            gx = Fn.conv2d(el2, sob[None, None], padding=1)                 # east
            gy = -Fn.conv2d(el2, sob.t()[None, None], padding=1)            # north (rows grow southwards)
            g = torch.cat([gx, gy], 1)
            m2 = (Fn.avg_pool2d(lm, 2) > 0).float()
            g = g / (g * m2).pow(2).sum().div(m2.sum() * 2).sqrt().clamp_min(1e-6)
            self.register_buffer("grad", g)
            self.register_buffer("m2", m2)

        def forward(self, x, season=None, aux=None):  # aux raw wind (u, v) at t0 [B, 2, N]
            a = self.e1(x)
            b = self.e2(Fn.max_pool2d(a, 2))
            wimg = to_img(aux.float())
            wh = Fn.avg_pool2d(wimg * land2d, 2) / Fn.avg_pool2d(land2d, 2).clamp_min(1e-6)
            with torch.autocast("cuda", enabled=False):
                b = self.att(b.float(), wh, self.grad, self.m2).to(b.dtype)
            c = self.drop(self.e3(Fn.max_pool2d(b, 2)))
            b = self.d2(torch.cat([self.u2(c), b], 1))
            a = self.d1(torch.cat([self.u1(b), a], 1))
            return self.head(a)

    # ------------------------------------------------------------------ model
    nout = len(LRL) if LRL else (6 if o["tol"] else (12 if o["arch"] == "mt" else 3))
    cin = len(keep_day) + (len(LRL) if LRL else 18 + 3) + st.shape[0] + 2 + 1 + (XO.shape[1] if XO is not None else 0)
    arch = o["arch"]
    if arch == "unet":
        net = UNet(cin, nout)
    elif arch in ("m1", "m1s", "m1c"):
        net = M1(cin, nout, ctx="sppf" if arch == "m1s" else "aspp", cbam=arch == "m1c")
    elif arch in ("m2a", "m2b", "m2c"):
        net = SeqWrap(cin, nout, {"m2a": "tcn", "m2b": "tf", "m2c": "ssm"}[arch])
    elif arch == "mt":
        net = UNet(cin, nout)
    elif arch == "gnn":
        net = GNN(cin, nout)
    elif arch == "wcab":
        net = UNetWCAB(cin, nout)
    elif arch == "m3":
        net = M3(cin, nout)
    elif arch == "m4":
        net = UNet(cin, nout, extra=WindDCN(64, 4))
    elif arch == "m5":
        net = M5(cin, nout)
    else:
        raise ValueError(arch)
    net = net.to(dev)
    i_u, i_v = names.index("u13"), names.index("v13")
    s_sl, s_el = snames.index("px_slope_mean"), snames.index("px_elev_mean")
    lr = 5e-4 if arch in ("m3", "m5") else 1e-3
    n_par = sum(p.numel() for p in net.parameters())
    log(f"arch {arch} opts {o} cin={cin} params={n_par / 1e6:.2f}M lr={lr} train {dates[tr_a]}..{dates[tr_b]}")

    def aux_of(t0, seq):
        if arch in ("m2a", "m2b", "m2c"):
            return seq
        if arch in ("gnn", "wcab"):  # raw 13:00 wind (m/s) at t0
            return X[t0][:, [i_u, i_v]].float() * (0.0 if o["nowind"] else 1.0)
        if arch == "m4":
            w = ((X[t0][:, [i_u, i_v]].float() - mu[[i_u, i_v]]) / sd[[i_u, i_v]])
            stt = st_full[[s_sl, s_el]][None].expand(len(t0), -1, -1)
            return to_img(torch.cat([w, stt], 1))
        return None

    st_full = (ST - ST.mean(1, keepdim=True)) / ST.std(1, keepdim=True).clamp_min(1e-3)
    train_t = torch.arange(tr_a, tr_b, device=dev)
    train_t = train_t[V[train_t + 1]]
    bs = 8
    if smoke:
        epochs = 1
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(train_t) // bs if not smoke else 30)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()

    def predict(a, b, seed):
        net.eval()
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        ts = torch.arange(max(a - 1, 0), min(b, T - 1), device=dev)
        outs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(ts), 16):  # same batching as u1 (keeps the forecast noise draws identical)
                tb = ts[i:i + 16]
                img, _, _, season, seq = batch(tb, gen)
                lo = net(img, season, aux_of(tb, seq)).float().view(len(tb), nout, H * W)[:, :, pix]
                outs.append(torch.sigmoid(lo).half().cpu())
        net.train()
        return ts.cpu().numpy(), torch.cat(outs).numpy()

    def tune_ap(ts, P):
        aps = []
        for k in (1, 2, 3):
            y = np.zeros((len(ts), N), np.float32)
            v = np.ones(len(ts), bool)
            for j in range(1, k + 1):
                tj = np.minimum(ts + j, T - 1)
                y = np.maximum(y, Y[torch.from_numpy(tj).to(dev)].float().cpu().numpy())
                v &= V[torch.from_numpy(tj).to(dev)].cpu().numpy() & (ts + j < T)
            aps.append(float(ap(y[v].ravel(), P[v, k - 1].ravel().astype(np.float32))))
        return aps

    if LRL:  # block labels / validity by cumulative sums (CPU), for the tune AP of the long-range heads
        csY = np.vstack([np.zeros((1, N), np.int32), np.cumsum(Y.cpu().numpy().astype(np.int32), 0)])
        csV = np.concatenate([[0], np.cumsum(~V.cpu().numpy())])

    def tune_ap_lr(ts, P, lo, hi):  # mean over leads of AP on the blocks inside [lo, hi] (day indices)
        aps = []
        for q, j in enumerate(LRL):
            a_, b_ = ts + LR_BLOCK * (j - 1) + 1, ts + LR_BLOCK * j  # block days a_..b_
            sel = (a_ >= lo) & (b_ <= hi) & (b_ < T)
            sel &= (csV[np.minimum(b_ + 1, T)] - csV[np.minimum(a_, T)]) == 0
            y = (csY[b_[sel] + 1] - csY[a_[sel]]) > 0
            aps.append(float(ap(y.ravel(), P[sel, q].ravel().astype(np.float32))))
        return aps

    if state is not None:  # predict-only on the train period
        ck = torch.load(io.BytesIO(state), map_location=dev, weights_only=False)
        assert int(ck["cin"]) == cin, (ck["cin"], cin)
        net.load_state_dict(ck["state"])
        ts, P = predict(idx(F["train"][0]), idx(F["train"][1]) + 1, 0)
        log(f"predict-only: train period {dates[ts[0]]}..{dates[ts[-1]]}, {len(ts)} days ({time.time() - t_all:.0f}s)")
        return pickle.dumps({"spec": spec, "fold": fold, "dates_start": meta["start"], "train_t0": ts, "train_p": P[:, :3], "mode": "predict_train"})
    ta, tb_ = idx(F["tune"][0]), idx(F["tune"][1]) + 1
    if smoke:
        tb_ = ta + 32
    best, best_state, bad, hist = -1.0, None, 0, []
    gen = torch.Generator(device=dev)
    gen.manual_seed(o["seed"])
    for ep in range(epochs):
        perm = train_t[torch.randperm(len(train_t), device=dev, generator=gen)]
        nb = len(perm) // bs if not smoke else 30
        tot, t_ep = 0.0, time.time()
        for s_ in range(nb):
            tb = perm[s_ * bs:(s_ + 1) * bs]
            img, y, m, season, seq = batch(tb, gen, lim_train)
            with torch.autocast("cuda", dtype=torch.float16):
                lo = net(img, season, aux_of(tb, seq)).float().view(len(y), nout, H * W)[:, :, pix]
            if arch == "mt":  # 1b: main BCE + 0.3 x (FRP>=5, both sensors) BCE + 0.1 x Poisson on the point count
                bce = Fn.binary_cross_entropy_with_logits(lo[:, :9], y[:, :9], reduction="none")
                loss = (bce[:, :3] * m[:, :3]).sum() / m[:, :3].sum().clamp_min(1)
                loss = loss + 0.3 * (bce[:, 3:9] * m[:, 3:9]).sum() / m[:, 3:9].sum().clamp_min(1)
                pn = Fn.poisson_nll_loss(lo[:, 9:12], y[:, 9:12], log_input=True, full=False, reduction="none")
                loss = loss + 0.1 * (pn * m[:, 9:12]).sum() / m[:, 9:12].sum().clamp_min(1)
            else:
                bce = Fn.binary_cross_entropy_with_logits(lo, y, reduction="none")
                nh = nout if LRL else 3
                loss = (bce[:, :nh] * m[:, :nh]).sum() / m[:, :nh].sum().clamp_min(1)
            if o["tol"]:
                loss = loss + 0.3 * (bce[:, 3:] * m[:, 3:]).sum() / m[:, 3:].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if arch not in ("unet", "mt"):  # u1 had no clipping: keep the reproduction exact (mt = u1 + extra heads)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        ts, P = predict(ta - LR_BACK, tb_, 5)
        aps = tune_ap_lr(ts, P, ta, tb_ - 1) if LRL else tune_ap(ts, P)
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "tune_ap": aps, "s": round(time.time() - t_ep)})
        log(f"epoch {ep} loss {tot / max(nb, 1):.4f} tune AP {[round(a, 4) for a in aps]} ({time.time() - t_ep:.0f}s/epoch, {time.time() - t_all:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f}GB)")
        score = float(np.mean(aps))
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(best_state)
    out = {"spec": spec, "opts": o, "fold": fold, "history": hist, "best_tune_ap_mean": best, "dates_start": meta["start"], "params": n_par}
    out["tune_t0"], P = predict(ta - LR_BACK, tb_, 5)
    out["tune_p"], out["tune_p_tol"] = (P if LRL else P[:, :3]), (P[:, 3:] if o["tol"] else None)
    ea, eb = idx(F["eval"][0]), idx(F["eval"][1]) + 1
    if smoke:
        eb = ea + 32
    out["eval_t0"], P = predict(ea - LR_BACK, eb, 12)
    out["eval_p"], out["eval_p_tol"] = (P if LRL else P[:, :3]), (P[:, 3:] if o["tol"] else None)
    if LRL:
        out["lr_leads"], out["lr_block"] = LRL, LR_BLOCK
    buf = io.BytesIO()
    torch.save({"state": best_state, "opts": o, "cin": cin}, buf)
    out["model"] = buf.getvalue()
    if arch == "wcab":  # learned wind / slope bias weights and the residual gate (auditability, arXiv 2609.17763)
        out["wcab"] = {k_: best_state[k_].float().cpu().numpy().round(5).tolist() for k_ in best_state if k_.endswith(("lam", "gam", "gate"))}
        log(f"wcab learned {out['wcab']}")
    out["elapsed_s"] = round(time.time() - t_all)
    log(f"done: best tune AP mean {best:.4f}, {out['elapsed_s']}s")
    return pickle.dumps(out)


def build_aux_targets() -> None:
    """1b targets (local): per (day, cell) of the U-Net arrays, from the training-time FIRMS store with script 18's
    default rules (archive + NRT after the archive end, NOAA-21 dropped, forest + wildland, LABEL_START):
    frp5 = some LU point has FRP >= 5 MW; both = S-NPP and NOAA-20 both have an LU point. Checked against y_lu."""
    import sys

    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from vnfire.config import LABEL_START
    meta = json.loads((LOCAL / "meta.json").read_text())
    dates = pd.DatetimeIndex(meta["dates"])
    inter = ROOT / "data" / "v4" / "interim"
    cols = ["satellite", "vn_date", "cell_idx", "fire_class", "frp"]
    p = pd.read_parquet(inter / "firms_points.parquet", columns=cols)
    nrt = pd.read_parquet(inter / "firms_nrt_points.parquet")
    last = p.groupby("satellite")["vn_date"].max()
    nrt = nrt[nrt["vn_date"] > nrt["satellite"].map(last).fillna(pd.Timestamp("1900-01-01"))]
    p = pd.concat([p, nrt[[c for c in cols if c in nrt.columns]]], ignore_index=True)
    sat = p["satellite"].astype(str).replace({"SNPP": "N", "Suomi NPP": "N", "J1": "N20", "NOAA-20": "N20", "1": "N20", "J2": "N21", "NOAA-21": "N21"})
    keep = (sat != "N21").to_numpy() & p["fire_class"].astype(str).isin(["forest", "wildland"]).to_numpy() & (p["vn_date"] >= pd.Timestamp(LABEL_START)).to_numpy()
    p, sat = p[keep], sat[keep]
    di = pd.Series(np.arange(len(dates)), index=dates).reindex(pd.to_datetime(p["vn_date"])).to_numpy()
    ok = ~np.isnan(di)
    t, c = di[ok].astype(np.int64), p["cell_idx"].to_numpy()[ok].astype(np.int64)
    frp = pd.to_numeric(p["frp"], errors="coerce").to_numpy()[ok]
    s = sat.to_numpy()[ok]
    T, N = len(dates), int(np.load(LOCAL / "y_lu.npy", mmap_mode="r").shape[1])
    anyp = np.zeros((T, N), np.int8)
    frp5 = np.zeros((T, N), np.int8)
    sn = np.zeros((T, N), np.int8)
    s20 = np.zeros((T, N), np.int8)
    anyp[t, c] = 1
    frp5[t[frp >= 5], c[frp >= 5]] = 1
    sn[t[s == "N"], c[s == "N"]] = 1
    s20[t[s == "N20"], c[s == "N20"]] = 1
    both = (sn & s20).astype(np.int8)
    y = np.load(LOCAL / "y_lu.npy")
    agree = float((anyp == (y > 0)).mean())
    print(f"[local] aux targets: LU cell-days {int(anyp.sum()):,} vs y_lu {int((y > 0).sum()):,} (agreement {agree:.6f}); "
          f"frp5 {int(frp5.sum()):,} ({frp5.sum() / max(anyp.sum(), 1):.1%}); both {int(both.sum()):,} ({both.sum() / max(anyp.sum(), 1):.1%})", flush=True)
    assert agree > 0.9999, "aux targets do not reproduce y_lu"
    np.savez_compressed(AUX_LOCAL, frp5=frp5, both=both)


@app.local_entrypoint()
def main(runs: str = "unet", folds: str = "B", smoke: bool = False, epochs: int = 30, predict_train: bool = False) -> None:
    have = {}
    try:
        for e in VOL.listdir("unet_v5"):
            have["unet_v5/" + Path(e.path).name] = e.size
        for e in VOL.listdir("v7"):
            have["v7/" + Path(e.path).name] = e.size
    except Exception:  # noqa: BLE001
        pass
    try:
        for e in VOL.listdir("v8"):
            have["v8/" + Path(e.path).name] = e.size
    except Exception:  # noqa: BLE001
        pass
    specs = [parse(r) for r in runs.split(",") if r]
    up = [(LOCAL / f, f"unet_v5/{f}") for f in FILES]
    v7 = ROOT / "data" / "05_multimodal_fusion" / "g010" / "v7_upload"
    if any(s["ob"] or s["cm"] for s in specs):
        up += [(v7 / f, f"v7/{f}") for f in ("X_ob.npy", "clear_aqua.npy") if (v7 / f).is_file()]
    if any(s["arch"] == "mt" for s in specs):
        if not AUX_LOCAL.is_file():
            build_aux_targets()
        up.append((AUX_LOCAL, "v8/aux_targets_v8.npz"))
    todo = [(p, r) for p, r in up if have.get(r) != p.stat().st_size]
    if todo:
        t = time.time()
        with VOL.batch_upload(force=True) as b:
            for p, r in todo:
                b.put_file(str(p), r)
        print(f"[local] uploaded {[r for _, r in todo]} in {time.time() - t:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if predict_train:  # score the TRAIN period with stored weights (runs_v7 = script 33 nets, runs_v8 = this script)
        pdir = OUT / "train_pred"
        pdir.mkdir(exist_ok=True)
        jobs = []
        for spec in [r for r in runs.split(",") if r]:
            for fold in folds.split(","):
                name = f"{spec.replace(':', '_')}_{fold}"
                if (pdir / f"{name}.pkl").is_file():
                    print(f"[local] cached train_pred/{name}", flush=True)
                    continue
                src = next(p for p in (OUT.parent / "runs_v7" / f"{name}.pt", OUT / f"{name}.pt") if p.is_file())
                jobs.append((spec, fold, src.read_bytes()))
        print(f"[local] predict-only on the train period: {[(s, f) for s, f, _ in jobs]}", flush=True)
        t = time.time()
        for res in train_run.starmap([(s, f, 1, False, b) for s, f, b in jobs], return_exceptions=True, order_outputs=False):
            if isinstance(res, Exception):
                print(f"[local] FAILED: {res}", flush=True)
                continue
            r = pickle.loads(res)
            name = f"{r['spec'].replace(':', '_')}_{r['fold']}"
            (pdir / f"{name}.pkl").write_bytes(res)
            print(f"[local] train_pred/{name}: {len(r['train_t0'])} days ({time.time() - t:.0f}s)", flush=True)
        return
    jobs = []
    for spec in [r for r in runs.split(",") if r]:
        parse(spec)
        for fold in folds.split(","):
            name = f"{spec.replace(':', '_')}{'_smoke' if smoke else ''}_{fold}"
            if (OUT / f"{name}.pkl").is_file():
                print(f"[local] cached {name}", flush=True)
                continue
            jobs.append((spec, fold, name))
    print(f"[local] launching {len(jobs)} runs in parallel: {[j[2] for j in jobs]}", flush=True)
    t = time.time()
    # results are written as soon as each run ends (order_outputs=False): a slow run never holds back the others
    for res in train_run.starmap([(s, f, epochs, smoke) for s, f, _ in jobs], return_exceptions=True, order_outputs=False):
        if isinstance(res, Exception):
            print(f"[local] FAILED: {res}", flush=True)
            continue
        r = pickle.loads(res)
        name = f"{r['spec'].replace(':', '_')}{'_smoke' if smoke else ''}_{r['fold']}"
        (OUT / f"{name}.pkl").write_bytes(pickle.dumps({k: v for k, v in r.items() if k != "model"}))
        (OUT / f"{name}.pt").write_bytes(r["model"])
        print(f"[local] {name}: best tune AP mean {r['best_tune_ap_mean']:.4f}, epochs {len(r['history'])}, "
              f"{r['elapsed_s']}s, params {r['params'] / 1e6:.2f}M ({time.time() - t:.0f}s)", flush=True)
