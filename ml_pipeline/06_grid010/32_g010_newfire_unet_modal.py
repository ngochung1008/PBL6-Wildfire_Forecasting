"""Grid 0.1° — NEW-FIRE U-Net (Modal GPU). Copy of 23_g010_v5_unet_modal.py (v5U's U-Net, left untouched) with ONE change:
3 extra output heads = fire in the cell in t0+1..t0+k ONLY for cells whose 3x3 was fire-free during t0-6..t0 ('clean', the
new-fire definition of 31_g010_newfire_eval.py). Loss = all-cells BCE (heads 0-2, as v5U) + NF_LAMBDA x BCE of heads 3-5 on
clean cells only; early stopping on the tune-year mean PR-AUC of the new-fire heads on clean cells. Predictions keep all
6 heads ([t0, 6, N]); 31_* blends heads 3-5 into v5U on clean cells. Same inputs, same tensors on the volume as v5U.
Run:  env/Scripts/python.exe -m modal run ml_pipeline/06_grid010/32_g010_newfire_unet_modal.py --folds A,B [--smoke]

--- original notes of script 23 ---
Grid 0.1° v5 — spatial U-Net on the whole Vietnam raster (Modal GPU), to be blended with the LightGBM ensemble.

Why: LightGBM scores each cell independently from hand-made neighbourhood features; a U-Net sees the whole map of the
as-of state + forecast weather at once (fire fronts, regional dryness patterns, terrain). The literature (Prapas 2021,
Kondylatos 2022, Eaturu & Vadrevu 2025 for SE Asia) finds conv models competitive; here it is used as a second, different
opinion: blend weights are fitted on the tune year only (script 24) and judged on folds A/B against the LightGBM ensemble.

Input per sample t0 (cells scattered on the 0.1° raster, padded to a multiple of 4):
  85 as-of-day channels (data/v5/unet/X_day.npy, LU label world) + 32 static + simulated forecast for t0+1..t0+3
  (ERA5 truth + empirical forecast-error pools exactly like the LightGBM pipeline; forecast rain drawn from the pool)
  + target-day fire climatology (LOYO) for t0+1..t0+3 + day-of-year sin/cos + land mask.
Output: 3 logits = fire on any day of t0+1..t0+k for k = 1, 2, 3 (24/48/72h windows), LU label.
Train t0 in the fold's train window (labels inside it), early stopping on the tune-year mean PR-AUC; predictions for
tune + eval periods with fixed noise seeds (tune 5, eval 12), same convention as the LightGBM runs.

Run:  env/Scripts/python.exe -m modal run ml_pipeline/06_grid010/23_g010_v5_unet_modal.py --folds A,B,F5 [--smoke]
Cost guard: T4, timeout 45 min per fold container.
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
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_unet"
VOL_NAME = "wildfire-g010-data"
REMOTE = "/vol/unet_v5"
FILES = ["X_day.npy", "nwp_truth.npy", "X_static.npy", "clim_ff.npy", "y_lu.npy", "valid.npy", "raster.npz", "pools.npz", "meta.json"]
FOLDS = {
    "A": {"train": ("2012-03-01", "2021-12-31"), "tune": ("2022-01-01", "2022-12-31"), "eval": ("2023-01-01", "2023-12-31")},
    "B": {"train": ("2012-03-01", "2022-12-31"), "tune": ("2023-01-01", "2023-12-31"), "eval": ("2024-01-01", "2024-12-31")},
    "F5": {"train": ("2012-03-01", "2025-12-31"), "tune": ("2026-01-01", "2026-07-31"), "eval": ("2026-10-23", "2026-12-10")},
}

app = modal.App("wildfire-g010-newfire-unet")
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
IMG = (modal.Image.debian_slim(python_version="3.12")
       .pip_install("torch==2.5.1", "numpy<2.2", "scikit-learn==1.5.2")
       .env({"PYTHONUNBUFFERED": "1"}))


@app.function(gpu="T4", image=IMG, volumes={"/vol": VOL}, timeout=45 * 60, memory=24576)
def train_fold(fold: str, cfg: dict) -> bytes:
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from sklearn.metrics import average_precision_score as ap

    t_all = time.time()
    dev = torch.device("cuda")
    log = lambda m: print(f"[unet {fold} {time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    d = Path(REMOTE)
    meta = json.loads((d / "meta.json").read_text())
    dates = np.array(meta["dates"], dtype="datetime64[D]")
    T = len(dates)
    X = torch.from_numpy(np.load(d / "X_day.npy")).to(dev)            # [T, C, N] fp16
    NWP = torch.from_numpy(np.load(d / "nwp_truth.npy")).to(dev)      # [T, 6, N] fp16 physical units
    CL = torch.from_numpy(np.load(d / "clim_ff.npy")).to(dev).float()  # [T, N]
    Y = torch.from_numpy(np.load(d / "y_lu.npy")).to(dev)              # [T, N] int8
    V = torch.from_numpy(np.load(d / "valid.npy")).to(dev)             # [T] bool
    ST = torch.from_numpy(np.load(d / "X_static.npy")).to(dev)        # [Cs, N]
    rz = np.load(d / "raster.npz")
    H0, W0 = int(rz["shape"][0]), int(rz["shape"][1])
    H, W = (H0 + 3) // 4 * 4, (W0 + 3) // 4 * 4
    pix = torch.from_numpy(rz["i"] * W + rz["j"]).long().to(dev)
    C, N = X.shape[1], X.shape[2]
    pz = np.load(d / "pools.npz")
    pools = {k: torch.from_numpy(pz[k]).to(dev) for k in pz.files}
    rain_edges = torch.tensor(meta["rain_bins"], device=dev)
    names = meta["day_names"]
    nwp_ch = [names.index(v) for v in meta["nwp_vars"]]
    log1p = set(meta["log1p"])
    month = torch.from_numpy((dates.astype("datetime64[M]").astype(int) % 12 + 1)).to(dev)
    dry_m = torch.zeros(13, dtype=torch.bool, device=dev)
    dry_m[meta["dry_months"]] = True
    doy = torch.from_numpy((dates - dates.astype("datetime64[Y]")).astype(int)).float().to(dev)
    idx = lambda s: int(np.searchsorted(dates, np.datetime64(s)))  # noqa: E731
    F = FOLDS[fold]
    tr_a, tr_b = max(idx(F["train"][0]) - 1, 0), idx(F["train"][1]) - 3
    smoke = cfg.get("smoke", False)

    # ---------------- normalisation on train days
    sub = torch.arange(tr_a, tr_b, 7, device=dev)
    xs = X[sub].float()
    mu = xs.mean(dim=(0, 2), keepdim=True)[0]
    sd = xs.std(dim=(0, 2), keepdim=True)[0].clamp_min(1e-3)
    del xs
    st = (ST - ST.mean(1, keepdim=True)) / ST.std(1, keepdim=True).clamp_min(1e-3)
    cl_mu, cl_sd = CL[sub].mean(), CL[sub].std().clamp_min(1e-6)

    def forecast(t0: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """[B, 18, N] normalised simulated forecasts for t0+1..t0+3 (truth + pooled residual; rain from the pool)."""
        out = []
        for j in (1, 2, 3):
            tj = (t0 + j).clamp_max(T - 1)
            tru = NWP[tj].float()  # [B, 6, N]
            rb = torch.bucketize(tru[:, 4], rain_edges, right=True)  # rain bin per cell (bins as in RAIN_BINS[1:-1])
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
            fc[:, 4] = res[:, 4].clamp_min(0)  # forecast rain comes from the pool, not truth + residual
            fc[:, 5] = fc[:, 5].clamp(0, 40)
            for q, ch in enumerate(nwp_ch):
                v = fc[:, q]
                if names[ch] in log1p:
                    v = torch.log1p(v)
                fc[:, q] = (v - mu[ch]) / sd[ch]
            out.append(fc)
        return torch.cat(out, 1)

    def batch(t0: torch.Tensor, gen: torch.Generator):
        B = len(t0)
        x = (X[t0].float() - mu) / sd
        cl = torch.stack([(CL[(t0 + j).clamp_max(T - 1)] - cl_mu) / cl_sd for j in (1, 2, 3)], 1)
        dd = doy[(t0 + 1).clamp_max(T - 1)] / 365.25 * 2 * np.pi
        cal = torch.stack([torch.sin(dd), torch.cos(dd)], 1)[:, :, None].expand(B, 2, N)
        feats = torch.cat([x, forecast(t0, gen), cl, st[None].expand(B, -1, -1), cal, torch.ones(B, 1, N, device=dev)], 1)
        img = torch.zeros(B, feats.shape[1], H * W, device=dev)
        img[:, :, pix] = feats
        img = img.view(B, -1, H, W)
        ys, ms = [], []
        for k in (1, 2, 3):
            yk = torch.zeros(B, N, device=dev)
            vk = torch.ones(B, dtype=torch.bool, device=dev)
            for j in range(1, k + 1):
                tj = (t0 + j).clamp_max(T - 1)
                yk = torch.maximum(yk, Y[tj].float())
                vk &= V[tj] & (t0 + j < T)
            ys.append(yk)
            ms.append(vk[:, None].expand(B, N).float())
        # clean: no fire in the 3x3 during t0-6..t0 (as-of state, known at issue time)
        f7 = torch.zeros(B, N, device=dev)
        for j in range(0, 7):
            f7 = torch.maximum(f7, Y[(t0 - j).clamp_min(0)].float())
        r7 = torch.zeros(B, 1, H * W, device=dev)
        r7[:, 0, pix] = f7
        near = Fn.max_pool2d(r7.view(B, 1, H, W), 3, stride=1, padding=1).view(B, H * W)[:, pix]
        clean = (near < 0.5).float()
        Ys, Ms = torch.stack(ys, 1), torch.stack(ms, 1)
        return img, torch.cat([Ys, Ys], 1), torch.cat([Ms, Ms * clean[:, None]], 1)

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())

    class UNet(nn.Module):
        def __init__(self, cin, w=cfg.get("width", 64)):
            super().__init__()
            self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
            self.drop = nn.Dropout2d(cfg.get("dropout", 0.1))
            self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2), block(4 * w, 2 * w)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2), block(2 * w, w)
            self.head = nn.Conv2d(w, 6, 1)

        def forward(self, x):
            a = self.e1(x)
            b = self.e2(Fn.max_pool2d(a, 2))
            c = self.drop(self.e3(Fn.max_pool2d(b, 2)))
            b = self.d2(torch.cat([self.u2(c), b], 1))
            a = self.d1(torch.cat([self.u1(b), a], 1))
            return self.head(a)

    cin = C + 18 + 3 + st.shape[0] + 2 + 1
    net = UNet(cin).to(dev)
    log(f"T={T} C={C} N={N} raster {H}x{W} cin={cin} params={sum(p.numel() for p in net.parameters()) / 1e6:.2f}M train t0 {dates[tr_a]}..{dates[tr_b]}")
    train_t = torch.arange(tr_a, tr_b, device=dev)
    train_t = train_t[V[train_t + 1]]
    epochs, bs = (1, 8) if smoke else (cfg.get("epochs", 40), cfg.get("batch", 8))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-4)
    steps = epochs * (len(train_t) // bs if not smoke else 30)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 1e-3), total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()

    def predict(a: int, b: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        net.eval()
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        ts = torch.arange(max(a - 1, 0), min(b, T - 1), device=dev)
        outs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(ts), 16):
                img, _, _ = batch(ts[i:i + 16], gen)
                lo = net(img).float().view(len(ts[i:i + 16]), 6, H * W)[:, :, pix]
                outs.append(torch.sigmoid(lo).half().cpu())
        net.train()
        return ts.cpu().numpy(), torch.cat(outs).numpy()

    def tune_ap(ts, P):
        """[AP all-cells heads k=1..3] + [AP new-fire heads on clean cells k=1..3]"""
        tt = torch.from_numpy(ts).to(dev)
        cleans = []
        for i in range(0, len(tt), 64):
            _, _, mm = batch(tt[i:i + 64], torch.Generator(device=dev).manual_seed(0))
            cleans.append((mm[:, 3] > 0.5) | (mm[:, 0] < 0.5))  # clean where valid; invalid rows dropped below via v
        CLN = torch.cat(cleans).cpu().numpy()
        aps, apn = [], []
        for k in (1, 2, 3):
            y = np.zeros((len(ts), N), np.float32)
            v = np.ones(len(ts), bool)
            for j in range(1, k + 1):
                tj = np.minimum(ts + j, T - 1)
                y = np.maximum(y, Y[torch.from_numpy(tj).to(dev)].float().cpu().numpy())
                v &= V[torch.from_numpy(tj).to(dev)].cpu().numpy() & (ts + j < T)
            aps.append(float(ap(y[v].ravel(), P[v, k - 1].ravel().astype(np.float32))))
            c = CLN & v[:, None]
            apn.append(float(ap(y[c], P[:, k + 2][c].astype(np.float32))))
        return aps + apn

    ta, tb = idx(F["tune"][0]), idx(F["tune"][1]) + 1
    best, best_state, bad, hist = -1.0, None, 0, []
    gen = torch.Generator(device=dev)
    gen.manual_seed(1)
    for ep in range(epochs):
        perm = train_t[torch.randperm(len(train_t), device=dev, generator=gen)]
        nb = len(perm) // bs if not smoke else 30
        tot = 0.0
        for s in range(nb):
            img, y, m = batch(perm[s * bs:(s + 1) * bs], gen)
            with torch.autocast("cuda", dtype=torch.float16):
                lo = net(img).float().view(len(y), 6, H * W)[:, :, pix]
            bce = Fn.binary_cross_entropy_with_logits(lo, y, reduction="none")
            loss = (bce[:, :3] * m[:, :3]).sum() / m[:, :3].sum().clamp_min(1) \
                + cfg.get("nf_lambda", 1.0) * (bce[:, 3:] * m[:, 3:]).sum() / m[:, 3:].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        ts, P = predict(ta, tb, 5)
        aps = tune_ap(ts, P)
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "tune_ap": aps})
        log(f"epoch {ep} loss {tot / max(nb, 1):.4f} tune AP all {[round(a, 4) for a in aps[:3]]} new {[round(a, 4) for a in aps[3:]]} ({time.time() - t_all:.0f}s)")
        score = float(np.mean(aps[3:]))
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 6):
                break
    net.load_state_dict(best_state)
    out = {"fold": fold, "cfg": cfg, "history": hist, "best_tune_ap_mean": best, "dates_start": meta["start"]}
    out["tune_t0"], out["tune_p"] = predict(ta, tb, 5)
    ea, eb = idx(F["eval"][0]), idx(F["eval"][1]) + 1
    out["eval_t0"], out["eval_p"] = predict(ea, eb, 12)
    buf = io.BytesIO()
    torch.save({"state": best_state, "mu": mu.cpu(), "sd": sd.cpu(), "cl_mu": float(cl_mu), "cl_sd": float(cl_sd), "cin": cin,
                "raster": (H, W)}, buf)
    out["model"] = buf.getvalue()
    out["elapsed_s"] = round(time.time() - t_all)
    log(f"done: best tune AP mean {best:.4f}, {out['elapsed_s']}s")
    return pickle.dumps(out)


@app.local_entrypoint()
def main(folds: str = "B", smoke: bool = False, epochs: int = 30, width: int = 64, lr: float = 1e-3, tag: str = "u2nf", nf_lambda: float = 1.0) -> None:
    # upload the tensors once (skip files already present with the same size)
    have = {}
    try:
        for e in VOL.listdir("unet_v5"):
            have[Path(e.path).name] = e.size
    except Exception:  # noqa: BLE001
        pass
    todo = [f for f in FILES if have.get(f) != (LOCAL / f).stat().st_size]
    if todo:
        t = time.time()
        with VOL.batch_upload(force=True) as b:
            for f in todo:
                b.put_file(str(LOCAL / f), f"unet_v5/{f}")
        print(f"[local] uploaded {todo} in {time.time() - t:.0f}s", flush=True)
    cfg = {"smoke": smoke, "epochs": epochs, "width": width, "lr": lr, "nf_lambda": nf_lambda}
    OUT.mkdir(parents=True, exist_ok=True)
    fl = folds.split(",")
    for fold, res in zip(fl, train_fold.map(fl, kwargs={"cfg": cfg})):
        r = pickle.loads(res)
        name = f"{tag}{'_smoke' if smoke else ''}_{fold}"
        (OUT / f"{name}.pkl").write_bytes(pickle.dumps({k: v for k, v in r.items() if k != "model"}))
        (OUT / f"{name}.pt").write_bytes(r["model"])
        print(f"[local] {name}: best tune new-fire AP mean {r['best_tune_ap_mean']:.4f}, epochs {len(r['history'])}, {r['elapsed_s']}s", flush=True)
