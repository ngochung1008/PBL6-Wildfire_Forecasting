"""Grid 0.1° X5s (v8) — inference for one as-of day (local CPU), the E9 engine with the GNN family added.

Model (data/05_multimodal_fusion/g010/models_x5s/manifest.json), per window k = 1, 2, 3 (24/48/72h):
    p_L2  = mean(LightGBM U-cond, LightGBM U-2018)          identical to v5U / E9 (same 6 boosters, same 201 features)
    p_U9  = mean over the 9 E9 nets of sigmoid(main heads)  identical to E9 (e9_nets.py), 141 input channels
    p_G3  = mean over 3 GNN seeds of sigmoid(outputs)       x5s_nets.py; same 141-channel raster + raw 13:00 wind (u13, v13)
    p     = sigmoid(a*logit(p_L2) + b*logit(p_U9) + g*logit(p_G3) + c)   stacked blend fitted on the tune period 2026-01..07
Warning policy, outputs and forecast handling: as in v5u_infer.py (columns p_x5s and p_gnn added).

X5F (models_x5f, 52_g010_x5f_package.py) = same nets, family-equal: p = sigmoid(a*logit(p_L2) + b*logit(0.75 p_U9 + 0.25 p_G3) + c).

    import x5s_infer as X; m = X.X5S(); df, info = m.predict("2024-03-15")        # X.X5F() for X5f
    env/Scripts/python.exe ml_pipeline/06_grid010/x5s_infer.py --qa [--x5f]      # hindcast vs the stored F5 run (2026-10-23..11-01)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e9_infer as E  # noqa: E402
import v5u_infer as V  # noqa: E402

PKG = V.G / "models_x5s"
PKG_X5F = V.G / "models_x5f"


class X5S(E.E9):
    TAG, NAME, PKG = "x5s", "X5s", PKG

    def __init__(self, feat_dir: Path = V.FEAT_LU, v4_dir: Path = V.V4_LU, pkg: Path | None = None):
        super().__init__(feat_dir, v4_dir, pkg or self.PKG)

    @staticmethod
    def blend_p(bl: dict, pl, pu, pg) -> np.ndarray:
        """stacked: separate logit weights for L2, the U-Net mean and the GNN mean"""
        return 1 / (1 + np.exp(-(bl["a_lgb"] * V.logit(pl) + bl["b_unet9"] * V.logit(pu) + bl["g_gnn"] * V.logit(pg) + bl["c"])))

    def _load_unet(self, pkg: Path) -> None:
        import torch

        super()._load_unet(pkg)  # the 9 E9 nets (manifest 'unet_ensemble') and the input normalisation self.ck
        sys.path.insert(0, str(pkg))
        keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            import x5s_nets  # the copy shipped with the package (= ml_pipeline/06_grid010/x5s_nets.py)
        finally:
            sys.dont_write_bytecode = keep
        H, W = self.ck["raster"]
        self.pix = self.R.i * W + self.R.j
        names = self.umeta["day_names"]
        self.gnets, self.i_wind = [], [names.index(c) for c in ("u13", "v13")]
        for spec in self.man["gnn_ensemble"]:
            ck = torch.load(pkg / spec["file"], map_location="cpu", weights_only=False)
            for key in ("mu", "sd"):
                assert torch.equal(ck[key], self.ck[key]), f"{spec['file']}: normalisation differs from the U-Nets"
            assert (ck["cl_mu"], ck["cl_sd"], tuple(ck["raster"]), ck["cin"]) == (self.ck["cl_mu"], self.ck["cl_sd"], tuple(self.ck["raster"]), self.ck["cin"])
            self.gnets.append(x5s_nets.build_gnn(ck["state"], int(ck["cin"]), int(ck["nout"]), self.pix, H, W))

    def wind_raw(self, t0: int) -> np.ndarray:
        """[2, cells] raw 13:00 u, v (m/s) at t0, as the X_day tensor the GNN was trained on (fp16, gaps = channel mean)"""
        mu = self.ck["mu"].numpy().reshape(-1)
        out = []
        for ci, n in zip(self.i_wind, ("u13", "v13")):
            a = self.day_array(n, t0)
            out.append(np.where(np.isfinite(a), a, mu[ci]).astype(np.float16).astype(np.float32))
        return np.stack(out)

    def nets_p(self, t0: int, fc: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """([3, cells] U9 mean, [3, cells] G3 mean) for the 24/48/72h windows (one input raster for both families)."""
        import torch

        img, dd, pix = self.unet_img(t0, fc)
        H, W = self.ck["raster"]
        x = torch.from_numpy(img.reshape(1, -1, H, W))
        season = torch.tensor([[np.sin(dd), np.cos(dd)]], dtype=torch.float32)
        wind = torch.from_numpy(self.wind_raw(t0)[None])
        P9, PG = np.zeros((3, len(pix)), np.float64), np.zeros((3, len(pix)), np.float64)
        with torch.no_grad():
            for net in self.nets:
                lo = net(x, season)[:, :3].numpy().reshape(3, H * W)[:, pix]
                P9 += 1 / (1 + np.exp(-lo.astype(np.float64)))
            for net in self.gnets:
                lo = net(x, season, wind)[:, :3].numpy().reshape(3, H * W)[:, pix]
                PG += 1 / (1 + np.exp(-lo.astype(np.float64)))
        return P9 / len(self.nets), PG / len(self.gnets)

    def predict(self, as_of, fc: dict[str, np.ndarray] | None = None, op: str = "fp_v5") -> tuple[pd.DataFrame, dict]:
        S = self.S
        t0 = S.date_index(pd.Timestamp(as_of))
        src = "real forecast"
        if fc is None:
            fc, src = self.truth_forecast(t0), "cube truth (perfect forecast, hindcast only)"
        pU, pG = self.nets_p(t0, fc)
        clean = self.clean_mask(t0)
        g = S.grid
        frames, info = [], {"as_of": str(S.dates[t0].date()), "forecast_source": src, "operating_point": op, "windows": {}}
        for h, k in V.K.items():
            w = self.man["windows"][h]
            pl = np.mean([b.predict(self.lgb_X(t0, k, names, fc)) for b, names in self.lgb[h]], axis=0)
            bl = w["blend"]
            p = self.blend_p(bl, pl, pU[k - 1], pG[k - 1])
            cal = np.interp(p, w["calibration"]["x"], w["calibration"]["y"])
            alert = cal >= w["threshold_f1_calibrated"] if op == "f1" else p >= w["threshold_fp_v5_raw_blend"]
            zones = V.nms_order(p, clean, self.R, V.N_ZONES)
            zc = np.zeros(S.n_cells, bool)
            zc[zones] = True
            inz = self.R.dilate(zc, 1)
            frames.append(pd.DataFrame({
                "cell_idx": np.arange(S.n_cells, dtype=np.int32), "grid_id": g["grid_id"].to_numpy(), "lat": g["lat_center"].to_numpy(),
                "lon": g["lon_center"].to_numpy(), "province": g.get("province_name", pd.Series([""] * S.n_cells)).to_numpy(),
                "window": h, "target_start": str((S.dates[t0] + pd.Timedelta(days=1)).date()),
                "target_end": str((S.dates[t0] + pd.Timedelta(days=k)).date()),
                "p_lgb": pl.astype(np.float32), "p_unet": pU[k - 1].astype(np.float32), "p_gnn": pG[k - 1].astype(np.float32),
                f"p_{self.TAG}": p.astype(np.float32), "p_cal": cal.astype(np.float32),
                "alert_A": alert.astype(np.int8), "zone_center_B": zc.astype(np.int8), "in_zone_B": inz.astype(np.int8),
                "clean": clean.astype(np.int8), "warned": (alert | inz).astype(np.int8)}))
            info["windows"][h] = {"alerts_A": int(alert.sum()), "zones_B": len(zones), "warned_cells": int((alert | inz).sum()),
                                  "mean_p": round(float(p.mean()), 5), "corr_unet9_gnn": round(float(np.corrcoef(pU[k - 1], pG[k - 1])[0, 1]), 3)}
        return pd.concat(frames, ignore_index=True), info


class X5F(X5S):
    """X5f: the 12 nets averaged (family-equal = net-equal), then E9's two-column logit blend with L2"""
    TAG, NAME, PKG = "x5f", "X5f", PKG_X5F

    @staticmethod
    def blend_p(bl: dict, pl, pu, pg) -> np.ndarray:
        pn = 0.75 * np.asarray(pu, np.float64) + 0.25 * np.asarray(pg, np.float64)
        return 1 / (1 + np.exp(-(bl["a_lgb"] * V.logit(pl) + bl["b_nets12"] * V.logit(pn) + bl["c"])))


def qa(cls=X5S) -> dict:
    """Perfect-forecast hindcast vs the stored F5 run (simulated forecasts) on 2026-10-23..11-01: rank agreement of the
    U-Net ensemble, of the GNN ensemble and of the blend (E9's check gave Spearman 0.993-0.995)."""
    import pickle

    from sklearn.metrics import average_precision_score as ap

    m = cls()
    S = m.S
    days = [d for d in pd.date_range("2026-10-23", "2026-11-01") if S.label_valid[S.date_index(d)]]
    runs = V.G / "runs_v4screen_foldF5_lu"
    rows = {h: [] for h in V.K}
    for d in days:
        df, _ = m.predict(d, None, "fp_v5")
        t0 = S.date_index(d)
        for h in V.K:
            x = df[df["window"] == h].sort_values("cell_idx")
            rows[h].append(pd.DataFrame({"t0": t0, "cell": np.arange(S.n_cells), "p": x[f"p_{m.TAG}"].to_numpy(), "pu": x["p_unet"].to_numpy(),
                                         "pg": x["p_gnn"].to_numpy()}))
        print(f"[{m.TAG} qa] {d.date()} done", flush=True)
    res = {"days": len(days), "first": str(days[0].date()), "last": str(days[-1].date()), "windows": {}}
    for h in V.K:
        st = pickle.loads((runs / f"A_new+blend{m.NAME}_{h}.pkl").read_bytes())["parts"]["eval"]
        ref = pd.DataFrame({"t0": st["t0"].astype(int), "cell": st["cell"].astype(int), "p_ref": st["p"], "pu_ref": st["p_unet9"],
                            "pg_ref": st["p_gnn"], "y": st["y"]})
        mm = pd.concat(rows[h]).merge(ref, on=["t0", "cell"])
        res["windows"][h] = {"rows": int(len(mm)), "spearman_blend": round(float(mm["p"].rank().corr(mm["p_ref"].rank())), 4),
                             "spearman_unet9": round(float(mm["pu"].rank().corr(mm["pu_ref"].rank())), 4),
                             "spearman_gnn3": round(float(mm["pg"].rank().corr(mm["pg_ref"].rank())), 4),
                             "pr_auc_hindcast": round(float(ap(mm["y"], mm["p"])), 4), "pr_auc_stored_run": round(float(ap(mm["y"], mm["p_ref"])), 4)}
        print(h, res["windows"][h], flush=True)
    (V.G / f"g010_{m.TAG}_infer_qa.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    C = X5F if "--x5f" in sys.argv else X5S
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--qa" in sys.argv:
        qa(C)
    else:
        mdl = C()
        df_, info_ = mdl.predict(args[0] if args else "2024-03-15")
        print(json.dumps(info_, indent=1))
