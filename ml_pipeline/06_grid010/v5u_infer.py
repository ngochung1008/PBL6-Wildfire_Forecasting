"""Grid 0.1° v5U — operational inference for one as-of day (local CPU, ~1 min).

Model (data/05_multimodal_fusion/g010/models_v5u/manifest.json), per window k = 1, 2, 3 (24/48/72h):
    p_L2  = mean(LightGBM U-cond, LightGBM U-2018)            201 features, rebuilt exactly as in 15_g010_v4_screen.py
    p_U   = U-Net (u1, fold F5) on the whole raster            141 channels, rebuilt exactly as in 23_g010_v5_unet_modal.py
    p     = sigmoid(a*logit(p_L2) + b*logit(p_U) + c)          blend weights fitted on the tune period 2026-01..07
Warning policy:
    tier A = cells with p >= threshold   (operating point 'fp_v5' = same false alarms as v5, or 'f1' = isotonic + F1)
    tier B = 40 zones/day: NMS (3x3) over LU-clean cells (no LU fire in the 3x3 during t0-6..t0), ranked by p

Weather for the three target days is a dict of daily arrays [3, cells] for t_max, rh_min, vpd13, wind_max, rain24, srad:
  * real raw forecast (Open-Meteo, operations)  — the models were trained with raw-forecast error statistics
  * or the cube's own weather ('truth' = perfect forecast, hindcast/QA only; flagged in the output)
The sensor-count feature nsens_plan_win is 2 (NOAA-20 + NOAA-21 since S-NPP ended on 2026-11-02).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.samples import FeatureStore  # noqa: E402

G = ROOT / "data" / "05_multimodal_fusion" / "g010"
PKG = G / "models_v5u"
FEAT_LU = ROOT / "data" / "v5" / "cube" / "feat_lu"
V4_LU = ROOT / "data" / "v5" / "cube" / "v4feat_lu"
UNET_META = ROOT / "data" / "v5" / "unet" / "meta.json"
CLIM_YEARS = list(range(2012, 2024))
K = {"24h": 1, "48h": 2, "72h": 3}
NWP_VARS = ("t_max", "rh_min", "vpd13", "wind_max", "rain24", "srad")
N_ZONES = 40
B3 = np.ones((3, 3), bool)
OPS_NSENS = 2.0


# ----------------------------------------------------------------------------- helpers shared with the training code
class Raster:  # identical to 11_g010_fresh_event_coverage.Raster
    def __init__(self, grid: pd.DataFrame):
        i = np.rint(grid["lat_center"].to_numpy() * 10).astype(int)
        j = np.rint(grid["lon_center"].to_numpy() * 10).astype(int)
        self.i, self.j = i - i.min(), j - j.min()
        self.shape = (self.i.max() + 1, self.j.max() + 1)

    def to2d(self, v):
        r = np.zeros(self.shape, bool)
        r[self.i, self.j] = v
        return r

    def dilate(self, v, rad=1):
        return ndimage.binary_dilation(self.to2d(v), structure=B3, iterations=rad)[self.i, self.j]


def nms_order(score: np.ndarray, clean: np.ndarray, R: Raster, nmax: int) -> list[int]:  # = 11b_g010_fresh_coverage_curve.nms_order
    blocked = np.zeros(R.shape, bool)
    got = []
    for c in np.flatnonzero(clean)[np.argsort(-score[clean], kind="stable")]:
        if blocked[R.i[c], R.j[c]]:
            continue
        got.append(c)
        blocked[max(R.i[c] - 1, 0): R.i[c] + 2, max(R.j[c] - 1, 0): R.j[c] + 2] = True
        if len(got) >= nmax:
            break
    return got


def clim_ff_at(S, T, cell):  # = 15_g010_v4_screen.clim_ff_at (LOYO for climatology years, else full)
    d = S.dates[0] + pd.to_timedelta(T, unit="D")
    doy = (d.dayofyear.to_numpy() - 1).clip(0, 365)
    yi = d.year.to_numpy() - CLIM_YEARS[0]
    v = S.clim["clim_ff"][doy, cell].astype(np.float64)
    m = (yi >= 0) & (yi < len(CLIM_YEARS))
    v[m] = S.clim_loyo["clim_ff"][yi[m], doy[m], cell[m]]
    return v


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- U-Net (same layers as the training code)
def _unet(cin: int, w: int = 64):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
            self.drop = nn.Dropout2d(0.1)
            self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2), block(4 * w, 2 * w)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2), block(2 * w, w)
            self.head = nn.Conv2d(w, 3, 1)

        def forward(self, x):
            a = self.e1(x)
            b = self.e2(Fn.max_pool2d(a, 2))
            c = self.drop(self.e3(Fn.max_pool2d(b, 2)))
            b = self.d2(torch.cat([self.u2(c), b], 1))
            a = self.d1(torch.cat([self.u1(b), a], 1))
            return self.head(a)

    return UNet()


class V5U:
    TAG = "v5u"  # output column p_<TAG>

    def __init__(self, feat_dir: Path = FEAT_LU, v4_dir: Path = V4_LU, pkg: Path = PKG):
        import lightgbm as lgb

        self.S = FeatureStore(feat_dir=feat_dir, mmap=True)
        self.feat_dir, self.v4_dir = feat_dir, v4_dir
        self.v4: dict[str, np.ndarray] = {}
        self.man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
        self.R = Raster(self.S.grid)
        self.lgb: dict[str, list] = {}
        self.names: dict[str, list[str]] = {}
        for h in K:
            ms = []
            for f in self.man["windows"][h]["lgb_models"]:
                b = lgb.Booster(model_file=str(pkg / f))
                spec = json.loads((pkg / f.replace(".txt", ".json")).read_text(encoding="utf-8"))
                assert b.feature_name() == spec["names"], f"feature order mismatch in {f}"
                ms.append((b, spec["names"]))
            self.lgb[h] = ms
        self.umeta = json.loads(UNET_META.read_text(encoding="utf-8"))
        self._load_unet(pkg)

    def _load_unet(self, pkg: Path) -> None:
        import torch

        ck = torch.load(pkg / self.man["unet"], map_location="cpu", weights_only=False)
        self.ck = ck
        self.net = _unet(int(ck["cin"]))
        self.net.load_state_dict(ck["state"])
        self.net.eval()

    # ------------------------------------------------------------------ inputs
    def v4a(self, n: str) -> np.ndarray:
        if n not in self.v4:
            self.v4[n] = np.load(self.v4_dir / f"{n}.npy", mmap_mode="r")
        return self.v4[n]

    def day_array(self, n: str, t0: int) -> np.ndarray:
        S = self.S
        if n in S.F:
            return np.asarray(S.F[n][t0], np.float32)
        src = self.feat_dir if (self.feat_dir / f"{n}.npy").is_file() else self.v4_dir
        return np.asarray(np.load(src / f"{n}.npy", mmap_mode="r")[t0], np.float32)

    def truth_forecast(self, t0: int) -> dict[str, np.ndarray]:
        """Perfect forecast from the cube (hindcast / QA only)."""
        S = self.S
        if t0 + 3 >= len(S.dates):
            raise ValueError("the cube has no weather for all three target days -> give a real forecast")
        return {v: np.stack([np.asarray(S.F[v][t0 + j], np.float32) for j in (1, 2, 3)]) for v in NWP_VARS}

    def _nwp_block(self, t0: int, k: int, fc: dict[str, np.ndarray]) -> np.ndarray:
        S, nC = self.S, self.S.n_cells
        cells = np.arange(nC)
        cols = []
        rain_sum = np.zeros(nC, np.float32)
        run_ = np.asarray(S.F["dry_days"][t0], np.float32).copy()
        vmax, rmin, wmax = np.full(nC, -np.inf, np.float32), np.full(nC, np.inf, np.float32), np.full(nC, -np.inf, np.float32)
        smin, ssum, wclim = np.full(nC, np.inf, np.float32), np.zeros(nC, np.float32), np.ones(nC)
        for j in range(1, k + 1):
            tmax = fc["t_max"][j - 1]
            rh = np.clip(fc["rh_min"][j - 1], 1, 100)
            vpd = np.maximum(fc["vpd13"][j - 1], 0)
            wind = np.maximum(fc["wind_max"][j - 1], 0)
            rain = np.maximum(fc["rain24"][j - 1], 0.0)
            sr = np.clip(fc["srad"][j - 1], 0, 40)
            cols += [tmax, rh, vpd, wind, rain, sr]
            smin, ssum = np.minimum(smin, sr), ssum + sr
            rain_sum += rain
            run_ = np.where(rain < 1.0, run_ + 1.0, 0.0)
            vmax, rmin, wmax = np.maximum(vmax, vpd), np.minimum(rmin, rh), np.maximum(wmax, wind)
            wclim *= 1 - clim_ff_at(S, np.full(nC, t0 + j), cells)
        cols += [rain_sum, run_, vmax, rmin, wmax, (1 - wclim).astype(np.float32), smin, ssum]
        return np.column_stack(cols).astype(np.float32)

    def lgb_X(self, t0: int, k: int, names: list[str], fc: dict[str, np.ndarray]) -> np.ndarray:
        S, nC = self.S, self.S.n_cells
        cells = np.arange(nC)
        base = S.make_X(np.full(nC, t0), cells, np.full(nC, k), use_loyo=True)
        n_base = len(S.feature_names())
        nwp = self._nwp_block(t0, k, fc)
        rest = names[n_base + nwp.shape[1]:]
        cond = bool(rest) and rest[-1] == "nsens_plan_win"
        v4n = rest[:-1] if cond else rest
        blocks = [base, nwp, np.column_stack([np.asarray(self.v4a(n)[cells] if n.startswith("b3s_") else self.v4a(n)[t0], np.float32) for n in v4n])]
        if cond:
            blocks.append(np.full((nC, 1), OPS_NSENS, np.float32))
        X = np.hstack(blocks)
        assert X.shape[1] == len(names), (X.shape, len(names))
        return X

    def unet_img(self, t0: int, fc: dict[str, np.ndarray]) -> tuple[np.ndarray, float, np.ndarray]:
        """U-Net input raster [cin, H*W] (normalisation of self.ck), day-of-year angle of t0+1, cell -> pixel index."""
        S, um, ck = self.S, self.umeta, self.ck
        names, log1p = um["day_names"], set(um["log1p"])
        mu, sd = ck["mu"].numpy().reshape(-1), ck["sd"].numpy().reshape(-1)
        x = np.zeros((len(names), S.n_cells), np.float32)
        for ci, n in enumerate(names):
            a = self.day_array(n, t0)
            if n in log1p:
                a = np.log1p(np.maximum(a, 0))
            if n == "lst":
                a = np.clip(a, 0, 60)
            a = np.where(np.isfinite(a), a, mu[ci])
            x[ci] = (a.astype(np.float16).astype(np.float32) - mu[ci]) / sd[ci]  # fp16 round trip = the exported tensors
        fcs = []
        for j in (1, 2, 3):
            vals = {"t_max": fc["t_max"][j - 1], "rh_min": np.clip(fc["rh_min"][j - 1], 1, 100), "vpd13": np.maximum(fc["vpd13"][j - 1], 0),
                    "wind_max": np.maximum(fc["wind_max"][j - 1], 0), "rain24": np.maximum(fc["rain24"][j - 1], 0), "srad": np.clip(fc["srad"][j - 1], 0, 40)}
            for v in um["nwp_vars"]:
                ch = names.index(v)
                a = np.asarray(vals[v], np.float32).astype(np.float16).astype(np.float32)
                if v in log1p:
                    a = np.log1p(a)
                fcs.append((a - mu[ch]) / sd[ch])
        cells = np.arange(S.n_cells)
        cl = [(clim_ff_at(S, np.full(S.n_cells, t0 + j), cells).astype(np.float16).astype(np.float32) - ck["cl_mu"]) / ck["cl_sd"] for j in (1, 2, 3)]
        ST = np.asarray(S.static, np.float32).T
        st = (ST - ST.mean(1, keepdims=True)) / np.maximum(ST.std(1, ddof=1, keepdims=True), 1e-3)
        d1 = S.dates[t0] + pd.Timedelta(days=1)
        dd = (d1.dayofyear - 1) / 365.25 * 2 * np.pi
        feats = np.concatenate([x, np.stack(fcs), np.stack(cl), st, np.full((1, S.n_cells), np.sin(dd)), np.full((1, S.n_cells), np.cos(dd)),
                                np.ones((1, S.n_cells))]).astype(np.float32)
        assert feats.shape[0] == int(ck["cin"]), (feats.shape, ck["cin"])
        H, W = ck["raster"]
        pix = self.R.i * W + self.R.j
        img = np.zeros((feats.shape[0], H * W), np.float32)
        img[:, pix] = feats
        return img, float(dd), pix

    def unet_p(self, t0: int, fc: dict[str, np.ndarray]) -> np.ndarray:
        """[3, cells] U-Net probabilities for the 24/48/72h windows."""
        import torch

        img, _, pix = self.unet_img(t0, fc)
        H, W = self.ck["raster"]
        with torch.no_grad():
            lo = self.net(torch.from_numpy(img.reshape(1, -1, H, W))).numpy().reshape(3, H * W)[:, pix]
        return 1 / (1 + np.exp(-lo))

    # ------------------------------------------------------------------ prediction + policy
    def clean_mask(self, t0: int) -> np.ndarray:
        Y = np.asarray(self.S.y_fire[max(t0 - 6, 0): t0 + 1]) > 0
        return ~self.R.dilate(Y.any(0), 1)

    def predict(self, as_of, fc: dict[str, np.ndarray] | None = None, op: str = "fp_v5") -> tuple[pd.DataFrame, dict]:
        S = self.S
        t0 = S.date_index(pd.Timestamp(as_of))
        src = "real forecast"
        if fc is None:
            fc, src = self.truth_forecast(t0), "cube truth (perfect forecast, hindcast only)"
        pU = self.unet_p(t0, fc)
        clean = self.clean_mask(t0)
        g = S.grid
        frames, info = [], {"as_of": str(S.dates[t0].date()), "forecast_source": src, "operating_point": op, "windows": {}}
        for h, k in K.items():
            w = self.man["windows"][h]
            pl = np.mean([b.predict(self.lgb_X(t0, k, names, fc)) for b, names in self.lgb[h]], axis=0)
            bl = w["blend"]
            p = 1 / (1 + np.exp(-(bl["a_lgb"] * logit(pl) + bl["b_unet"] * logit(pU[k - 1]) + bl["c"])))
            cal = np.interp(p, w["calibration"]["x"], w["calibration"]["y"])
            alert = cal >= w["threshold_f1_calibrated"] if op == "f1" else p >= w["threshold_fp_v5_raw_blend"]
            zones = nms_order(p, clean, self.R, N_ZONES)
            zc = np.zeros(S.n_cells, bool)
            zc[zones] = True
            inz = self.R.dilate(zc, 1)
            frames.append(pd.DataFrame({
                "cell_idx": np.arange(S.n_cells, dtype=np.int32), "grid_id": g["grid_id"].to_numpy(), "lat": g["lat_center"].to_numpy(),
                "lon": g["lon_center"].to_numpy(), "province": g.get("province_name", pd.Series([""] * S.n_cells)).to_numpy(),
                "window": h, "target_start": str((S.dates[t0] + pd.Timedelta(days=1)).date()),
                "target_end": str((S.dates[t0] + pd.Timedelta(days=k)).date()),
                "p_lgb": pl.astype(np.float32), "p_unet": pU[k - 1].astype(np.float32), f"p_{self.TAG}": p.astype(np.float32), "p_cal": cal.astype(np.float32),
                "alert_A": alert.astype(np.int8), "zone_center_B": zc.astype(np.int8), "in_zone_B": inz.astype(np.int8),
                "clean": clean.astype(np.int8), "warned": (alert | inz).astype(np.int8)}))
            info["windows"][h] = {"alerts_A": int(alert.sum()), "zones_B": len(zones), "warned_cells": int((alert | inz).sum()),
                                  "mean_p": round(float(p.mean()), 5), "corr_lgb_unet": round(float(np.corrcoef(pl, pU[k - 1])[0, 1]), 3)}
        return pd.concat(frames, ignore_index=True), info
