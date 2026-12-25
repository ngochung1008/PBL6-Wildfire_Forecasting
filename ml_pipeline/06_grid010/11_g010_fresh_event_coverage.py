"""Grid 0.1° — does every NEW fire get at least one warned cell nearby? (v3 WBNnR, pseudo-tests 2023 + 2024). Local CPU.

"New fire event" (cháy mới) = connected group (8-neighbour, same t0) of cells that burn in the window (t0+1..t0+k) while
no cell of their 3×3 neighbourhood burned in t0-6..t0. Covered at radius r if any warned cell lies within r cells
(r=1 → 3×3 ≈ 33 km box, r=2 → 5×5 ≈ 55 km box) of any cell of the event.

Alert policies, all with the SAME number of warned cells per day as v3's operating threshold (equal patrol area):
  raw      v3 as is (isotonic on the tune year + F1 threshold)
  qXX      XX% of the day's quota is reserved for "clean" cells (no fire in their 3×3 for 7 days), ranked by p
  qXX_nms  same, but clean cells are picked with non-max suppression (no two clean alerts within 1 cell) → wider coverage
Also: where do the "late" false alarms come from (persistence or real forecast)?
Writes data/05_multimodal_fusion/g010/g010_v3_fresh_coverage.json.
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/11_g010_fresh_event_coverage.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402

RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v3_fresh_coverage.json"
K = {"24h": 1, "48h": 2, "72h": 3}
QUOTAS = (0.2, 0.35, 0.5)
B3 = np.ones((3, 3), bool)


class Raster:
    def __init__(self, grid: pd.DataFrame):
        i = np.rint(grid["lat_center"].to_numpy() * 10).astype(int)
        j = np.rint(grid["lon_center"].to_numpy() * 10).astype(int)
        self.i, self.j = i - i.min(), j - j.min()
        self.shape = (self.i.max() + 1, self.j.max() + 1)

    def to2d(self, v: np.ndarray) -> np.ndarray:
        r = np.zeros(self.shape, bool)
        r[self.i, self.j] = v
        return r

    def to1d(self, r: np.ndarray) -> np.ndarray:
        return r[self.i, self.j]

    def dilate(self, v: np.ndarray, rad: int) -> np.ndarray:
        return self.to1d(ndimage.binary_dilation(self.to2d(v), structure=B3, iterations=rad)) if rad else v


def pick(p: np.ndarray, n: int, clean: np.ndarray, q: float, nms: bool, R: Raster) -> np.ndarray:
    a = np.zeros(len(p), bool)
    nq = int(round(n * q))
    if nq:
        order = np.flatnonzero(clean)[np.argsort(-p[clean])]
        if not nms:
            a[order[:nq]] = True
        else:
            blocked = np.zeros(R.shape, bool)
            got = 0
            for c in order:
                if blocked[R.i[c], R.j[c]]:
                    continue
                a[c] = True
                got += 1
                blocked[max(R.i[c] - 1, 0): R.i[c] + 2, max(R.j[c] - 1, 0): R.j[c] + 2] = True
                if got >= nq:
                    break
    rest = n - int(a.sum())
    if rest > 0:
        order = np.argsort(-np.where(a, -np.inf, p))
        a[order[:rest]] = True
    return a


def main() -> None:
    S = FeatureStore(mmap=True)
    YF = np.asarray(S.y_fire, dtype=bool)
    R = Raster(S.grid)
    C = S.n_cells
    out: dict = {}
    for h, k in K.items():
        acc: dict[str, dict] = {}
        late_src: list[pd.DataFrame] = []
        n_days = 0
        for fold in ("A", "B"):
            r = pickle.loads((RUNS / f"WBNnR_{fold}_{h}.pkl").read_bytes())
            e, tu = r["parts"]["eval"], r["parts"]["tune"]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], tu["y"])
            th = best_f1_threshold(np.asarray(tu["y"]), iso.predict(tu["p"]))
            df = pd.DataFrame({"t0": e["t0"], "cell": e["cell"], "p": iso.predict(e["p"]), "y": e["y"].astype(bool)})
            for t0, d in df.groupby("t0"):
                p = np.full(C, -1.0)
                y = np.zeros(C, bool)
                p[d["cell"].to_numpy()] = d["p"].to_numpy()
                y[d["cell"].to_numpy()] = d["y"].to_numpy()
                past = YF[max(t0 - 6, 0): t0 + 1].any(0)  # fire in the cell t0-6..t0
                hot = R.dilate(past, 1)  # cell or a neighbour burned in the last 7 days
                clean = ~hot & (p >= 0)
                fresh = y & ~hot
                lab, n_ev = ndimage.label(R.to2d(fresh), structure=B3)
                ev = R.to1d(lab)
                raw = p >= th
                n = int(raw.sum())
                n_days += 1
                pols = {"raw": raw}
                for q in QUOTAS:
                    pols[f"q{int(q * 100)}"] = pick(p, n, clean, q, False, R)
                    pols[f"q{int(q * 100)}_nms"] = pick(p, n, clean, q, True, R)
                for name, a in pols.items():
                    s = acc.setdefault(name, {"alerts": 0, "tp": 0, "pos": 0, "ev": 0, "cov1": 0, "cov2": 0, "n_near2": [],
                                              "fresh_cells": 0, "fresh_tp": 0, "alerts_clean": 0})
                    s["alerts"] += int(a.sum()); s["tp"] += int((a & y).sum()); s["pos"] += int(y.sum())
                    s["fresh_cells"] += int(fresh.sum()); s["fresh_tp"] += int((a & fresh).sum())
                    s["alerts_clean"] += int((a & clean).sum())
                    if n_ev:
                        d1, d2 = R.dilate(a, 1), R.dilate(a, 2)
                        cnt5 = ndimage.convolve(R.to2d(a).astype(np.int32), np.ones((5, 5), np.int32), mode="constant")
                        idx = np.arange(1, n_ev + 1)
                        s["ev"] += n_ev
                        s["cov1"] += int((np.asarray(ndimage.maximum(R.to2d(d1), lab, idx)) > 0).sum())
                        s["cov2"] += int((np.asarray(ndimage.maximum(R.to2d(d2), lab, idx)) > 0).sum())
                        s["n_near2"] += list(np.asarray(ndimage.maximum(cnt5, lab, idx)).astype(int))
                # where do v3's "late" false alarms come from?
                T = YF.shape[0]
                late = np.zeros(C, bool)
                for j in range(k + 1, k + 4):
                    late |= YF[min(t0 + j, T - 1)]
                fpl = raw & ~y & late
                if fpl.any():
                    late_src.append(pd.DataFrame({"burn_le3d": YF[max(t0 - 2, 0): t0 + 1].any(0)[fpl],
                                                  "burn_le30d": YF[max(t0 - 29, 0): t0 + 1].any(0)[fpl], "hot": hot[fpl]}))
        rows = {}
        for name, s in acc.items():
            nn = np.asarray(s.pop("n_near2"))
            rows[name] = {
                "o_canh_bao_ngay": round(s["alerts"] / n_days, 1),
                "precision": round(s["tp"] / max(s["alerts"], 1), 3), "recall": round(s["tp"] / max(s["pos"], 1), 3),
                "so_vu_moi": s["ev"], "vu_moi_ngay": round(s["ev"] / n_days, 1),
                "phu_vu_moi_3x3": round(s["cov1"] / max(s["ev"], 1), 3), "phu_vu_moi_5x5": round(s["cov2"] / max(s["ev"], 1), 3),
                "vu_moi_co_>=3_o_trong_5x5": round(float((nn >= 3).mean()), 3) if len(nn) else None,
                "recall_o_moi": round(s["fresh_tp"] / max(s["fresh_cells"], 1), 3),
                "ty_le_canh_bao_o_sach": round(s["alerts_clean"] / max(s["alerts"], 1), 3),
            }
        L = pd.concat(late_src)
        out[h] = {"policies": rows, "late_fp": {"n": len(L), "chay_trong_3_ngay_qua": round(L["burn_le3d"].mean(), 3),
                                                 "chay_trong_30_ngay_qua": round(L["burn_le30d"].mean(), 3),
                                                 "o_hoac_lan_can_chay_7_ngay": round(L["hot"].mean(), 3)}}
        print(f"\n===== {h} ===== late FP:", out[h]["late_fp"])
        print(pd.DataFrame(rows).T.to_string())
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
