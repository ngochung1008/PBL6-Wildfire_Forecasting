"""Grid 0.1° — how many extra "clean-cell" warnings/day are needed to cover X% of NEW fire events, and is v3 better than
simple rankings? (pseudo-tests 2023 + 2024, local CPU). Same event definition as 11_g010_fresh_event_coverage.py.

Only clean cells (no fire in their 3×3 for 7 days) are ranked, with non-max suppression (no two picks within 1 cell).
Rankings: v3 p · Nesterov P (Kiểm lâm) · cell fire rate of the last 365 days (ff_rate_365d) · random forest cells.
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/11b_g010_fresh_coverage_curve.py
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.samples import FeatureStore  # noqa: E402

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cov", HERE / "11_g010_fresh_event_coverage.py")
cov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cov)

RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v3_fresh_coverage_curve.json"
NS = (10, 20, 40, 80, 160, 320)


def nms_order(score: np.ndarray, clean: np.ndarray, R, nmax: int) -> list[int]:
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


def main() -> None:
    S = FeatureStore(mmap=True)
    YF = np.asarray(S.y_fire, dtype=bool)
    R = cov.Raster(S.grid)
    C = S.n_cells
    forest = S.grid["is_forest_eligible"].to_numpy(bool)
    rng = np.random.default_rng(0)
    out = {}
    for h in ("24h", "72h"):
        hits = {m: {n: [0, 0] for n in NS} for m in ("v3", "nesterov", "clim", "random")}
        n_ev_tot = 0
        for fold in ("A", "B"):
            e = pickle.loads((RUNS / f"WBNnR_{fold}_{h}.pkl").read_bytes())["parts"]["eval"]
            df = pd.DataFrame({"t0": e["t0"], "cell": e["cell"], "p": e["p"], "y": e["y"].astype(bool)})
            for t0, d in df.groupby("t0"):
                y = np.zeros(C, bool); p = np.full(C, -1.0)
                y[d["cell"].to_numpy()] = d["y"].to_numpy(); p[d["cell"].to_numpy()] = d["p"].to_numpy()
                hot = R.dilate(YF[max(t0 - 6, 0): t0 + 1].any(0), 1)
                clean = ~hot & (p >= 0)
                lab, n_ev = ndimage.label(R.to2d(y & ~hot), structure=cov.B3)
                if not n_ev:
                    continue
                n_ev_tot += n_ev
                idx = np.arange(1, n_ev + 1)
                scores = {"v3": p, "nesterov": np.asarray(S.F["nesterov_log"][t0], dtype=float),
                          "clim": np.asarray(S.F["ff_rate_365d"][t0], dtype=float),
                          "random": rng.random(C) + forest}
                for m, sc in scores.items():
                    order = nms_order(np.nan_to_num(sc, nan=-1e9), clean, R, max(NS))
                    for n in NS:
                        a = np.zeros(C, bool); a[order[:n]] = True
                        for ri, rad in enumerate((1, 2)):
                            hits[m][n][ri] += int((np.asarray(ndimage.maximum(R.to2d(R.dilate(a, rad)), lab, idx)) > 0).sum())
        res = {m: {n: {"3x3": round(v[0] / n_ev_tot, 3), "5x5": round(v[1] / n_ev_tot, 3)} for n, v in hm.items()} for m, hm in hits.items()}
        out[h] = {"n_events": n_ev_tot, "coverage": res}
        print(f"\n===== {h}  ({n_ev_tot} vụ mới) — phủ 3x3 / 5x5 theo số ô sạch cảnh báo thêm mỗi ngày")
        print(pd.DataFrame({m: {n: f"{v['3x3']:.2f} / {v['5x5']:.2f}" for n, v in r.items()} for m, r in res.items()}).to_string())
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
