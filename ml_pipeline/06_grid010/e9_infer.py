"""Grid 0.1° E9 (v7) — inference for one as-of day (local CPU), same engine as v5U with the U-Net part replaced.

Model (data/05_multimodal_fusion/g010/models_e9/manifest.json), per window k = 1, 2, 3 (24/48/72h):
    p_L2  = mean(LightGBM U-cond, LightGBM U-2018)          identical to v5U (same 6 boosters, same 201 features)
    p_U9  = mean over 9 nets of sigmoid(main heads)         unet x3, unet:tol x3, m1s x3 (e9_nets.py), 141 input channels
                                                            rebuilt exactly as for v5U (v5u_infer.V5U.unet_img)
    p     = sigmoid(a*logit(p_L2) + b*logit(p_U9) + c)      blend weights fitted on the tune period 2026-01..07
Warning policy, outputs and forecast handling: as in v5u_infer.py (column p_e9 instead of p_v5u).

    import e9_infer as E; m = E.E9(); df, info = m.predict("2024-03-15")
    env/Scripts/python.exe ml_pipeline/06_grid010/e9_infer.py --qa      # hindcast vs the stored F5 run (2026-10-23..11-01)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5u_infer as V  # noqa: E402

PKG = V.G / "models_e9"


class E9(V.V5U):
    TAG = "e9"

    def __init__(self, feat_dir: Path = V.FEAT_LU, v4_dir: Path = V.V4_LU, pkg: Path = PKG):
        super().__init__(feat_dir, v4_dir, pkg)

    def _load_unet(self, pkg: Path) -> None:
        import torch

        sys.path.insert(0, str(pkg))
        keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ inside the package folder
        try:
            import e9_nets  # the copy shipped with the package (= ml_pipeline/06_grid010/e9_nets.py)
        finally:
            sys.dont_write_bytecode = keep

        self.nets, self.ck = [], None
        for spec in self.man["unet_ensemble"]:
            ck = torch.load(pkg / spec["file"], map_location="cpu", weights_only=False)
            if self.ck is None:
                self.ck = ck
                H, W = ck["raster"]
                land = torch.zeros(1, 1, H * W)
                land[0, 0, torch.from_numpy(self.R.i * W + self.R.j).long()] = 1
                self.land2d = land.view(1, 1, H, W)
            for key in ("mu", "sd"):
                assert torch.equal(ck[key], self.ck[key]), f"{spec['file']}: normalisation differs"
            assert (ck["cl_mu"], ck["cl_sd"], tuple(ck["raster"]), ck["cin"]) == (self.ck["cl_mu"], self.ck["cl_sd"], tuple(self.ck["raster"]), self.ck["cin"])
            net = e9_nets.build(ck["arch"], int(ck["cin"]), int(ck["nout"]), self.land2d)
            net.load_state_dict(ck["state"])  # strict: same layers as the training code
            net.eval()
            self.nets.append(net)

    def unet_p(self, t0: int, fc: dict[str, np.ndarray]) -> np.ndarray:
        """[3, cells] mean probability of the 9 nets for the 24/48/72h windows."""
        import torch

        img, dd, pix = self.unet_img(t0, fc)
        H, W = self.ck["raster"]
        x = torch.from_numpy(img.reshape(1, -1, H, W))
        season = torch.tensor([[np.sin(dd), np.cos(dd)]], dtype=torch.float32)
        P = np.zeros((3, len(pix)), np.float64)
        with torch.no_grad():
            for net in self.nets:
                lo = net(x, season)[:, :3].numpy().reshape(3, H * W)[:, pix]
                P += 1 / (1 + np.exp(-lo.astype(np.float64)))
        return P / len(self.nets)


def qa() -> dict:
    """Perfect-forecast hindcast vs the stored F5 run (simulated forecasts) on 2026-10-23..11-01: rank agreement of the
    U-Net ensemble and of the blend (the same check as 28_g010_v5u_daily.py --qa for v5U: Spearman 0.987-0.992)."""
    import pickle

    from sklearn.metrics import average_precision_score as ap

    m = E9()
    S = m.S
    days = [d for d in pd.date_range("2026-10-23", "2026-11-01") if S.label_valid[S.date_index(d)]]
    runs = V.G / "runs_v4screen_foldF5_lu"
    rows = {h: [] for h in V.K}
    for d in days:
        df, _ = m.predict(d, None, "fp_v5")
        t0 = S.date_index(d)
        for h in V.K:
            x = df[df["window"] == h].sort_values("cell_idx")
            rows[h].append(pd.DataFrame({"t0": t0, "cell": np.arange(S.n_cells), "p": x["p_e9"].to_numpy(), "pu": x["p_unet"].to_numpy()}))
        print(f"[e9 qa] {d.date()} done", flush=True)
    res = {"days": len(days), "first": str(days[0].date()), "last": str(days[-1].date()), "windows": {}}
    for h in V.K:
        st = pickle.loads((runs / f"A_new+blendE9_{h}.pkl").read_bytes())["parts"]["eval"]
        ref = pd.DataFrame({"t0": st["t0"].astype(int), "cell": st["cell"].astype(int), "p_ref": st["p"], "pu_ref": st["p_unet"], "y": st["y"]})
        mm = pd.concat(rows[h]).merge(ref, on=["t0", "cell"])
        res["windows"][h] = {"rows": int(len(mm)), "spearman_blend": round(float(mm["p"].rank().corr(mm["p_ref"].rank())), 4),
                             "spearman_unet9": round(float(mm["pu"].rank().corr(mm["pu_ref"].rank())), 4),
                             "pr_auc_hindcast": round(float(ap(mm["y"], mm["p"])), 4), "pr_auc_stored_run": round(float(ap(mm["y"], mm["p_ref"])), 4)}
        print(h, res["windows"][h], flush=True)
    (V.G / "g010_e9_infer_qa.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    if "--qa" in sys.argv:
        qa()
    else:
        mdl = E9()
        df_, info_ = mdl.predict(sys.argv[1] if len(sys.argv) > 1 else "2024-03-15")
        print(json.dumps(info_, indent=1))
