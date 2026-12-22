"""Patrol shortlist policies on the test period: national top-K vs per-province top 5% (34 units, 2025).

Both policies flag the same number of cells per day (K = sum of the provincial quotas), so the comparison is fair.
For each policy and score (v4 fire_core, official Nesterov P x fuel, fire climatology) we report:
  * recall: share of forest-fire cell-days caught by the shortlist;
  * precision: share of shortlisted cell-days that burned;
  * provinces whose shortlist caught nothing although they had fires (coverage gaps);
  * recall by province, so every provincial Kiểm lâm unit sees its own number.

Output: reports/v4/province_policy.json, reports/v4/PROVINCE_POLICY.md
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from vnfire.admin2025 import province_table
from vnfire.config import REPORTS_V4, TEST_START
from vnfire.eval.evaluate import baseline_scores
from vnfire.features.samples import FeatureStore
from vnfire.models.forecaster import Forecaster

LEADS = (1, 3, 7, 14, 30)
FRAC = 0.05


def _province_masks(prov: np.ndarray) -> tuple[list[str], list[np.ndarray], np.ndarray]:
    names = sorted(p for p in np.unique(prov) if p)
    members = [np.nonzero(prov == p)[0] for p in names]
    quota = np.array([max(1, int(np.ceil(FRAC * len(m)))) for m in members])
    return names, members, quota


HYBRID_MIN = (1, 2)  # hybrid policies: every province gets this many cells, the rest of K by national rank


def _shortlists(score_day: np.ndarray, members: list[np.ndarray], quota: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks for one day's scores over all cells; every policy flags exactly K = sum(quota) cells."""
    n = len(score_day)
    k = int(quota.sum())
    order = np.argsort(-score_day, kind="stable")
    nat = np.zeros(n, bool)
    nat[order[:k]] = True
    prov = np.zeros(n, bool)
    within = [m[np.argsort(-score_day[m], kind="stable")] for m in members]
    for w, q in zip(within, quota):
        prov[w[:q]] = True
    out = {"national_topK": nat, "per_province_top5pct": prov}
    for mn in HYBRID_MIN:
        h = np.zeros(n, bool)
        for w in within:
            h[w[:mn]] = True
        rest = order[~h[order]][: max(0, k - int(h.sum()))]
        h[rest] = True
        out[f"hybrid_min{mn}_per_province"] = h
    return out


def evaluate(leads=LEADS) -> dict:
    t_all = time.perf_counter()
    store = FeatureStore()
    fc = Forecaster().bind(store)
    pt = province_table()
    if pt is None:
        raise FileNotFoundError("data/v4/static/cell_province.parquet is missing")
    prov = store.grid["grid_id"].map(pt.set_index("grid_id")["province"]).fillna("").to_numpy()
    names, members, quota = _province_masks(prov)
    pid = np.full(store.n_cells, -1)
    for i, m in enumerate(members):
        pid[m] = i
    last = store.dates[np.nonzero(store.label_valid)[0].max()]
    feat = store.feature_names()
    res: dict = {"test_period": [str(TEST_START), str(last.date())], "province_units": len(names),
                 "cells_per_day_shortlist": int(quota.sum()), "rule": f"top {FRAC:.0%} of each province (>=1 cell)",
                 "leads": {}}
    for L in leads:
        tk = time.perf_counter()
        rows = store.full_grid_rows(TEST_START, last, L)
        X = store.make_X(rows["t0"], rows["cell"], rows["lead"])
        scores = {"v4": fc.predict("fire_core", X, L)}
        b = baseline_scores(store, X, feat)
        scores["nesterov"] = b["nesterov_P"]
        scores["climatology"] = b["climatology"]
        y = rows["y"].astype(bool)
        days = rows["T"]
        order = np.lexsort((rows["cell"], days))  # rows are day-major already; keep it explicit
        y, days, cells = y[order], days[order], rows["cell"][order]
        n = store.n_cells
        n_days = len(y) // n
        Y = y.reshape(n_days, n)
        assert (cells.reshape(n_days, n) == np.arange(n)).all()
        entry: dict = {"days": int(n_days), "fire_cell_days": int(Y.sum())}
        def _count(cells_hit: np.ndarray) -> np.ndarray:
            q = pid[cells_hit]
            return np.bincount(q[q >= 0], minlength=len(names))

        fires_by_prov = _count(np.nonzero(Y)[1])
        for sname, s in scores.items():
            S = s[order].reshape(n_days, n)
            pols = list(_shortlists(S[0], members, quota))
            hit = {q: np.zeros(len(names)) for q in pols}
            tp = {q: 0 for q in pols}
            for d in range(n_days):
                masks = _shortlists(S[d], members, quota)
                yd = Y[d]
                for q, msk in masks.items():
                    tp[q] += int((msk & yd).sum())
                    if yd.any():
                        hit[q] += _count(np.nonzero(msk & yd)[0])
            total = int(Y.sum()); flagged = int(quota.sum()) * n_days
            entry[sname] = {}
            rec = {}
            for q in pols:
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = np.where(fires_by_prov > 0, hit[q] / fires_by_prov, np.nan)
                rec[q] = r
                entry[sname][q] = {"recall": round(tp[q] / total, 4), "precision": round(tp[q] / flagged, 4),
                                   "provinces_with_fires_but_zero_hits": int(((fires_by_prov > 0) & (hit[q] == 0)).sum()),
                                   "median_province_recall": round(float(np.nanmedian(r)), 4)}
            entry[sname]["by_province"] = {
                nm: {"fire_cell_days": int(f), **{f"recall_{q}": None if np.isnan(rec[q][i]) else round(float(rec[q][i]), 4) for q in pols}}
                for i, (nm, f) in enumerate(zip(names, fires_by_prov))}
        res["leads"][int(L)] = entry
        v = entry["v4"]
        print(f"[province L={L:2d}] v4 recall " + " ".join(f"{q}={v[q]['recall']}/zero={v[q]['provinces_with_fires_but_zero_hits']}"
              for q in v if q != "by_province") + f" | nesterov per-province={entry['nesterov']['per_province_top5pct']['recall']}"
              f" ({time.perf_counter() - tk:.0f}s)", flush=True)
    res["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    REPORTS_V4.mkdir(parents=True, exist_ok=True)
    (REPORTS_V4 / "province_policy.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(res)
    return res


POLICY_VI = {"national_topK": "Toàn quốc", "per_province_top5pct": "Theo tỉnh (5% mỗi tỉnh)",
             "hybrid_min1_per_province": "Lai (mỗi tỉnh ≥1 ô)", "hybrid_min2_per_province": "Lai (mỗi tỉnh ≥2 ô)"}


def write_markdown(res: dict) -> None:
    L = sorted(int(k) for k in res["leads"])
    get = lambda k: res["leads"].get(str(k)) or res["leads"].get(k)
    out = ["# Danh sách ưu tiên tuần tra: toàn quốc, theo tỉnh và lai (34 đơn vị, 2025)", "",
           f"Tập test {res['test_period'][0]} → {res['test_period'][1]}. Mỗi ngày mọi cách đều chọn đúng "
           f"**{res['cells_per_day_shortlist']} ô** (khoảng 5,6% cả nước). Recall = tỉ lệ ô-ngày có cháy rừng (VIIRS) nằm trong danh sách. "
           "\"Tỉnh bỏ trắng\" = tỉnh có cháy trong kỳ test nhưng danh sách không bắt được ô-ngày nào.", "",
           "| Lead | Điểm số | Cách chọn | Recall | Precision | Tỉnh bỏ trắng | Recall trung vị của các tỉnh |",
           "|---:|---|---|---:|---:|---:|---:|"]
    lab = {"v4": "v4", "nesterov": "Nesterov P", "climatology": "Khí hậu"}
    for k in L:
        e = get(k)
        for s in ("v4", "nesterov", "climatology"):
            for q, name in POLICY_VI.items():
                if q in e[s]:
                    a = e[s][q]
                    out.append(f"| {k} | {lab[s]} | {name} | {a['recall']:.3f} | {a['precision']:.3f} | "
                               f"{a['provinces_with_fires_but_zero_hits']} | {a['median_province_recall']:.3f} |")
    bp = get(1)["v4"]["by_province"]
    pols = [q for q in POLICY_VI if f"recall_{q}" in next(iter(bp.values()))]
    out += ["", "## Recall theo từng tỉnh, lead 1 (v4)", "",
            "| Tỉnh (2025) | Ô-ngày cháy | " + " | ".join(POLICY_VI[q] for q in pols) + " |", "|---|---:|" + "---:|" * len(pols)]
    fmt = lambda v: "—" if v is None else f"{v:.3f}"
    for nm in sorted(bp, key=lambda x: -bp[x]["fire_cell_days"]):
        r = bp[nm]
        out.append(f"| {nm} | {r['fire_cell_days']} | " + " | ".join(fmt(r[f'recall_{q}']) for q in pols) + " |")
    (REPORTS_V4 / "PROVINCE_POLICY.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    evaluate()
