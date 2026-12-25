"""Grid 0.1° — v3 decision + the ONE real-Test scoring (local CPU).

Order is fixed (pre-registered) so that the Test cannot influence any choice:
  1. DATA DECISION on the folds (pseudo-test 2023 + 2024): WBNnR (v3 data: 64-cell error pools + forecast radiation)
     vs WBNn (v2 data). Rule: adopt v3 iff ΔTP CI > 0 at ≥ 2 windows and the CI upper bound ≥ 0 at all 3.
  2. ALERT POLICY on the folds, for the chosen variant: P1 national F1 threshold vs P2 per-region F1 thresholds
     (both chosen on the tune year). Rule: adopt P2 iff pooled North recall rises ≥ +0.05 and F1 drops ≤ 0.01.
     Decisions 1–2 are written to disk BEFORE any Test prediction is read.
  3. REAL TEST (2025-01-01 → 2026-12-10), chosen final model only (trained ≤ 2023, early stopping/threshold on 2024),
     simulated NWP on all 2,793 cells: PR-AUC (+ day-bootstrap CI), lift, operating point, new fires, North; also on
     the 0.25° Test period (issue days 2025-07-01 → 2026-11-13) next to the old 0.25° M1_v5; vnfire hand-off criteria.
  4. REAL FORECASTS: the same final boosters re-scored with archived Open-Meteo forecasts on 64 cells (Test period).

Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/08_g010_v3_final_evaluate.py
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _mod(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


E = _mod("g010_eval", "02_g010_evaluate.py")
W1 = _mod("g010_win1", "03_g010_window_eval.py")
M3 = _mod("g010_v3", "07_g010_v3_final_modal.py")

from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.features.cube import CLIM_YEARS  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402
from vnfire.regions import NORTH, REGION_NAMES, region_codes_of  # noqa: E402

RUNS_V2 = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_win"
RUNS_V3 = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3"
OUT_DIR = ROOT / "data" / "05_multimodal_fusion" / "g010"
DECISION = OUT_DIR / "g010_v3_decision.json"
OUT_JSON = OUT_DIR / "g010_v3_final_eval.json"
OUT_MD = ROOT / "reports" / "GRID010_V3_FINAL_TEST_REPORT.md"
ARCHIVE = ROOT / "data" / "v4" / "interim" / "nwp" / "openmeteo_prevruns_v3_64cells.parquet"
WINDOWS = M3.WINDOWS
OVERLAP_025 = ("2025-07-01", "2026-11-13")
MIN_REGION_POS = 50


def load(path: Path) -> dict[str, Any]:
    return pickle.loads(path.read_bytes())


def keyed(t0, cell) -> np.ndarray:
    return np.asarray(t0, np.int64) * 4096 + np.asarray(cell, np.int64)


def iso_fit(p, y) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)


def policy_alerts(tune: dict, ev: dict, region: np.ndarray, per_region: bool) -> np.ndarray:
    """Alerts on `ev` from thresholds chosen on `tune` (isotonic calibration on tune; F1 national or per region)."""
    iso = iso_fit(tune["p"], tune["y"])
    qt, qe = iso.predict(tune["p"]), iso.predict(ev["p"])
    th_nat = best_f1_threshold(tune["y"], qt)
    a = qe >= th_nat
    if per_region:
        rt, re_ = region[tune["cell"]], region[ev["cell"]]
        for r in range(len(REGION_NAMES)):
            mt = rt == r
            if tune["y"][mt].sum() < MIN_REGION_POS:
                continue
            a[re_ == r] = qe[re_ == r] >= best_f1_threshold(tune["y"][mt], qt[mt])
    return a


def op_metrics(a, y, new, north, n_days) -> dict[str, float]:
    tp = int((a & (y == 1)).sum())
    prec, rec = tp / max(int(a.sum()), 1), tp / max(int(y.sum()), 1)
    return {"alerts_per_day": round(float(a.sum() / n_days), 1), "km2_per_day": round(float(a.sum() / n_days * W1.KM2_010)),
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
            "recall_new": round(float((a & (y == 1) & new).sum() / max(((y == 1) & new).sum(), 1)), 3),
            "recall_north": round(float((a & (y == 1) & north).sum() / max(((y == 1) & north).sum(), 1)), 3)}


def boot_ap(t0, y, p, n=300, seed=3) -> list[float]:
    rng = np.random.default_rng(seed)
    ud, di = np.unique(t0, return_inverse=True)
    o = np.argsort(-p, kind="mergesort")
    ys, dd = y[o].astype(np.float64), di[o]
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud)).astype(np.float64)[dd]
        tp, fp = np.cumsum(ys * w), np.cumsum((1 - ys) * w)
        out.append(float(np.sum(ys * w * tp / np.maximum(tp + fp, 1e-12)) / max(tp[-1], 1e-12)))
    return [round(float(np.quantile(out, 0.025)), 4), round(float(np.quantile(out, 0.975)), 4)]


def main() -> None:
    t_start = time.time()
    store = FeatureStore(mmap=True)
    region = region_codes_of(store.grid).astype(np.int64)
    north_cell = np.isin(region, [REGION_NAMES.index(r) for r in NORTH])
    ff3 = store.F["ff_3d"]
    res: dict[str, Any] = {"decision": {}, "policy": {}, "test": {}, "real_nwp": {}}

    # ---------------------------------------------------------------- 1. data decision (folds only)
    pooled: dict[str, dict[str, list]] = {h: {"y": [], "t0": [], "WBNn": [], "WBNnR": [], "budget": 0.0} for h in WINDOWS}
    fold_parts: dict[str, dict[str, dict]] = {}
    for h in WINDOWS:
        for f in ("A", "B"):
            a2, a3 = load(RUNS_V2 / f"WBNn_{f}_{h}.pkl")["parts"], load(RUNS_V3 / f"WBNnR_{f}_{h}.pkl")["parts"]
            for part in ("tune", "eval"):
                assert np.array_equal(keyed(a2[part]["t0"], a2[part]["cell"]), keyed(a3[part]["t0"], a3[part]["cell"])), "rows differ"
            fold_parts[f"{h}_{f}"] = {"WBNn": a2, "WBNnR": a3}
            ev, tu = a2["eval"], a2["tune"]
            a_b = policy_alerts({k: tu[k] for k in ("p", "y", "cell")}, {k: ev[k] for k in ("p", "y", "cell")}, region, False)
            pooled[h]["budget"] += float((a_b & (ev["y"] == 0)).sum())
            pooled[h]["y"].append(ev["y"])
            pooled[h]["t0"].append(ev["t0"])
            pooled[h]["WBNn"].append(a2["eval"]["p"].astype(np.float64))
            pooled[h]["WBNnR"].append(a3["eval"]["p"].astype(np.float64))
            res["decision"].setdefault(h, {})[f] = {v: round(float(average_precision_score(x["eval"]["y"], x["eval"]["p"])), 5)
                                                     for v, x in (("WBNn", a2), ("WBNnR", a3))}
    wins_ok, none_worse = 0, True
    for h in WINDOWS:
        P = pooled[h]
        y, t0 = np.concatenate(P["y"]), np.concatenate(P["t0"])
        fpd = P["budget"] / len(np.unique(t0))
        bs = E.fast_boot(t0, y, np.concatenate(P["WBNn"]), np.concatenate(P["WBNnR"]), fpd)
        res["decision"][h]["WBNnR_minus_WBNn"] = bs
        wins_ok += bs["d_tp"]["lo"] > 0
        none_worse &= bs["d_tp"]["hi"] >= 0
        print(f"[decision {h}] WBNnR − WBNn ΔTP {bs['d_tp']['mean']:+.0f} [{bs['d_tp']['lo']:+.0f},{bs['d_tp']['hi']:+.0f}] "
              f"ΔPR {bs['d_pr']['mean']:+.4f}", flush=True)
    chosen = "WBNnR" if (wins_ok >= 2 and none_worse) else "WBNn"
    res["decision"]["chosen"] = chosen
    res["decision"]["rule"] = "WBNnR iff ΔTP CI>0 at >=2 windows and CI upper >=0 at all 3"

    # ---------------------------------------------------------------- 2. alert policy (folds only, chosen variant)
    for h in WINDOWS:
        acc = {"P1": [], "P2": []}
        ys, news, norths, nd = [], [], [], 0
        for f in ("A", "B"):
            pr = fold_parts[f"{h}_{f}"][chosen]
            tu, ev = pr["tune"], pr["eval"]
            for pol, per in (("P1", False), ("P2", True)):
                acc[pol].append(policy_alerts(tu, ev, region, per))
            ys.append(ev["y"])
            news.append(np.asarray(ff3[ev["t0"].astype(np.int64), ev["cell"].astype(np.int64)]) == 0)
            norths.append(north_cell[ev["cell"]])
            nd += len(np.unique(ev["t0"]))
        y, new, nb = np.concatenate(ys), np.concatenate(news), np.concatenate(norths)
        res["policy"][h] = {pol: op_metrics(np.concatenate(v), y, new, nb, nd) for pol, v in acc.items()}
        print(f"[policy {h}] {res['policy'][h]}", flush=True)
    p2_ok = all(res["policy"][h]["P2"]["recall_north"] - res["policy"][h]["P1"]["recall_north"] >= 0.05 and
                res["policy"][h]["P1"]["f1"] - res["policy"][h]["P2"]["f1"] <= 0.01 for h in WINDOWS)
    policy = "P2" if p2_ok else "P1"
    res["policy"]["chosen"] = policy
    res["policy"]["rule"] = "P2 iff North recall +>=0.05 and F1 drop <=0.01 at all windows"
    DECISION.write_text(json.dumps({"variant": chosen, "policy": policy, "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "decision": res["decision"], "policy_eval": res["policy"]}, indent=1, ensure_ascii=False,
                                   default=float), encoding="utf-8")
    print(f"[decision] variant={chosen} policy={policy} -> {DECISION} (written before reading Test)", flush=True)

    # ---------------------------------------------------------------- 3. real Test, chosen final model only
    nD, nC = len(store.dates), store.n_cells
    o25 = W1.old_025()
    res["old_025"] = o25
    finals = {h: load(RUNS_V3 / f"{chosen}_F_{h}.pkl") for h in WINDOWS}
    i0, i1 = store.date_index(OVERLAP_025[0]), store.date_index(OVERLAP_025[1])
    for h, k in WINDOWS.items():
        r = finals[h]
        tu, te = r["parts"]["tune"], r["parts"]["eval"]
        y, t0, cell = te["y"].astype(np.int8), te["t0"].astype(np.int64), te["cell"].astype(np.int64)
        p = te["p"].astype(np.float64)
        new, nb = np.asarray(ff3[t0, cell]) == 0, north_cell[cell]
        a_pol = policy_alerts(tu, te, region, policy == "P2")
        a_nat = policy_alerts(tu, te, region, False)
        T: dict[str, Any] = {}
        for tag, m in (("full", np.ones(len(y), bool)), ("overlap_025", (t0 >= i0) & (t0 <= i1))):
            nd = len(np.unique(t0[m]))
            pr = float(average_precision_score(y[m], p[m]))
            T[tag] = {"rows": int(m.sum()), "days": nd, "base": round(float(y[m].mean()), 4), "pr_auc": round(pr, 4),
                      "pr_auc_ci": boot_ap(t0[m], y[m], p[m]), "lift": round(pr / y[m].mean(), 1),
                      "pr_auc_new": round(float(average_precision_score(y[m & new], p[m & new])), 4),
                      "pr_auc_north": round(float(average_precision_score(y[m & nb], p[m & nb])), 4),
                      "op": op_metrics(a_pol[m], y[m], new[m], nb[m], nd),
                      "op_national": op_metrics(a_nat[m], y[m], new[m], nb[m], nd)}
        reg = {}
        for rr in range(len(REGION_NAMES)):
            mr = region[cell] == rr
            if y[mr].sum() > 0:
                reg[REGION_NAMES[rr]] = {"positives": int(y[mr].sum()), "pr_auc": round(float(average_precision_score(y[mr], p[mr])), 4),
                                         "recall": round(float((a_pol & mr & (y == 1)).sum() / y[mr].sum()), 3)}
        T["by_region"] = reg
        T["rounds"], T["top_features"] = r["rounds"], r["top_features"][:10]
        res["test"][h] = T
        print(f"[TEST {h}] full PR {T['full']['pr_auc']} {T['full']['pr_auc_ci']} lift {T['full']['lift']} op {T['full']['op']} | "
              f"0.25-period PR {T['overlap_025']['pr_auc']} op {T['overlap_025']['op']}", flush=True)

    # ---------------------------------------------------------------- 4. real archived forecasts on 64 cells
    import lightgbm as lgb

    arc = pd.read_parquet(ARCHIVE)
    arc["date"] = pd.to_datetime(arc["date"])
    arc = arc[arc["date"] >= "2025-01-01"]
    rad = M3.VARIANTS[chosen]["rad"]
    vlist = list(M3.NWP_VARS) + (["srad"] if rad else [])
    di_all = ((arc["date"] - store.dates[0]).dt.days).to_numpy()
    look = {(int(c), int(d), int(l)): i for i, (c, d, l) in enumerate(zip(arc["cell_idx"], di_all, arc["lead"]))}
    vals = arc[vlist].to_numpy(np.float32)
    year0 = CLIM_YEARS[0]
    for h, k in WINDOWS.items():
        te = finals[h]["parts"]["eval"]
        cells64 = np.array(sorted(arc["cell_idx"].unique()))
        sel = np.isin(te["cell"].astype(np.int64), cells64)
        t0, cell, y = te["t0"][sel].astype(np.int64), te["cell"][sel].astype(np.int64), te["y"][sel].astype(np.int8)
        p_sim = te["p"][sel].astype(np.float64)
        idx = np.full((len(t0), k), -1, np.int64)
        for j in range(1, k + 1):
            idx[:, j - 1] = [look.get((c, t + j, j), -1) for c, t in zip(cell, t0)]
        ok = (idx >= 0).all(axis=1)
        ok &= np.isfinite(vals[np.maximum(idx, 0)]).all(axis=(1, 2))
        t0, cell, y, p_sim, idx = t0[ok], cell[ok], y[ok], p_sim[ok], idx[ok]
        n = len(t0)
        cols = []
        rain_sum = np.zeros(n, np.float32)
        run = np.asarray(store.F["dry_days"][t0, cell], np.float32).copy()
        vmax, rmin, wmax = np.full(n, -np.inf, np.float32), np.full(n, np.inf, np.float32), np.full(n, -np.inf, np.float32)
        smin, ssum, wclim = np.full(n, np.inf, np.float32), np.zeros(n, np.float32), np.ones(n)
        for j in range(1, k + 1):
            fc = vals[idx[:, j - 1]]
            tmax, rh, vpd, wind, rain = fc[:, 0], np.clip(fc[:, 1], 1, 100), np.maximum(fc[:, 2], 0), np.maximum(fc[:, 3], 0), np.maximum(fc[:, 4], 0)
            cols += [tmax, rh, vpd, wind, rain]
            if rad:
                sr = np.clip(fc[:, 5], 0, 40)
                cols.append(sr)
                smin, ssum = np.minimum(smin, sr), ssum + sr
            rain_sum += rain
            run = np.where(rain < 1.0, run + 1.0, 0.0)
            vmax, rmin, wmax = np.maximum(vmax, vpd), np.minimum(rmin, rh), np.maximum(wmax, wind)
            d = store.dates[0] + pd.to_timedelta(t0 + j, unit="D")
            doy = (d.dayofyear.to_numpy() - 1).clip(0, 365)
            yi = d.year.to_numpy() - year0
            cf = store.clim["clim_ff"][doy, cell].astype(np.float64)
            mm = (yi >= 0) & (yi < len(CLIM_YEARS))
            cf[mm] = store.clim_loyo["clim_ff"][yi[mm], doy[mm], cell[mm]]
            wclim *= 1 - cf
        cols += [rain_sum, run, vmax, rmin, wmax, (1 - wclim).astype(np.float32)]
        if rad:
            cols += [smin, ssum]
        X = np.hstack([store.make_X(t0, cell, np.full(n, k), use_loyo=True), np.column_stack(cols).astype(np.float32)])
        bst = lgb.Booster(model_str=finals[h]["model"])
        assert bst.num_feature() == X.shape[1]
        p_real = bst.predict(X)
        tu = finals[h]["parts"]["tune"]
        iso = iso_fit(tu["p"], tu["y"])
        th = best_f1_threshold(tu["y"], iso.predict(tu["p"]))

        def rep(pp):
            a = iso.predict(pp) >= th
            tp = int((a & (y == 1)).sum())
            return {"pr_auc": round(float(average_precision_score(y, pp)), 4), "precision": round(tp / max(int(a.sum()), 1), 3),
                    "recall": round(tp / max(int(y.sum()), 1), 3)}
        res["real_nwp"][h] = {"cells": int(len(np.unique(cell))), "rows": int(n), "positives": int(y.sum()), "base": round(float(y.mean()), 4),
                              "simulated_nwp": rep(p_sim), "real_nwp": rep(p_real),
                              "corr_sim_real": round(float(np.corrcoef(p_sim, p_real)[0, 1]), 3)}
        print(f"[real NWP {h}] {res['real_nwp'][h]}", flush=True)
    res["elapsed_s"] = round(time.time() - t_start, 1)
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    write_report(res)
    print(f"[v3] DONE -> {OUT_JSON}, {OUT_MD} ({res['elapsed_s']}s)", flush=True)


def write_report(r: dict[str, Any]) -> None:
    ch, pol = r["decision"]["chosen"], r["policy"]["chosen"]
    L = ["# LƯỚI 0,1° — v3: DỮ LIỆU NWP MỚI, NGƯỠNG THEO VÙNG VÀ LẦN CHẤM DUY NHẤT TRÊN TEST THẬT", "",
         "Thứ tự cố định (đặt trước): (1) chọn dữ liệu trên fold A/B → (2) chọn cách đặt ngưỡng trên fold A/B → ghi quyết định ra "
         "đĩa → (3) mới đọc Test thật cho mô hình đã chọn → (4) kiểm lại bằng dự báo thật trên 64 ô.", "",
         "## 1. Chọn dữ liệu: v3 (sai số 64 ô + dự báo bức xạ) so với v2 (sai số 16 ô)", "",
         "Quy tắc: chọn v3 nếu CI ΔTP > 0 ở ≥ 2 khung và không khung nào kém có ý nghĩa.", "",
         "| Khung | PR-AUC v2 (2023 / 2024) | PR-AUC v3 (2023 / 2024) | ΔTP v3 − v2 [CI 95%] | ΔPR-AUC |", "|---|---|---|---|---|"]
    for h in WINDOWS:
        d = r["decision"][h]
        b = d["WBNnR_minus_WBNn"]
        L.append(f"| {h} | {d['A']['WBNn']:.4f} / {d['B']['WBNn']:.4f} | {d['A']['WBNnR']:.4f} / {d['B']['WBNnR']:.4f} | "
                 f"{b['d_tp']['mean']:+.0f} [{b['d_tp']['lo']:+.0f}, {b['d_tp']['hi']:+.0f}] | {b['d_pr']['mean']:+.4f} [{b['d_pr']['lo']:+.4f}, {b['d_pr']['hi']:+.4f}] |")
    L += ["", f"**→ Chọn `{ch}`.**", "", "## 2. Cách đặt ngưỡng: toàn quốc (P1) so với theo vùng (P2), gộp 2023 + 2024", "",
          "Quy tắc: chọn P2 nếu recall miền Bắc tăng ≥ 0,05 và F1 giảm ≤ 0,01 ở cả 3 khung.", "",
          "| Khung | Cách | Cảnh báo/ngày | Precision | Recall | F1 | Recall cháy mới | Recall miền Bắc |", "|---|---|---|---|---|---|---|---|"]
    for h in WINDOWS:
        for p in ("P1", "P2"):
            o = r["policy"][h][p]
            L.append(f"| {h} | {p} | {o['alerts_per_day']} | {o['precision']} | {o['recall']} | {o['f1']} | {o['recall_new']} | {o['recall_north']} |")
    L += ["", f"**→ Chọn `{pol}`.**", "", "## 3. Test thật 2025-01-01 → 2026-12-10 (chấm một lần)", "",
          f"Mô hình `{ch}` train 2012-03 → 2023, dừng sớm và đặt ngưỡng trên 2024. NWP mô phỏng (ERA5 + sai số thật) cho cả 2.793 ô.", "",
          "| Khung | Tỉ lệ cháy | PR-AUC [CI 95%] | Lift | PR cháy mới | PR miền Bắc | Cảnh báo/ngày · km² | Precision | Recall | F1 | Recall mới | Recall Bắc |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in WINDOWS:
        t = r["test"][h]["full"]
        o = t["op"]
        L.append(f"| {h} | {t['base']:.2%} | **{t['pr_auc']:.3f}** [{t['pr_auc_ci'][0]:.3f}, {t['pr_auc_ci'][1]:.3f}] | {t['lift']}× | {t['pr_auc_new']:.3f} | "
                 f"{t['pr_auc_north']:.3f} | {o['alerts_per_day']} · {o['km2_per_day']:,} | {o['precision']} | {o['recall']} | {o['f1']} | {o['recall_new']} | {o['recall_north']} |")
    L += ["", "### So với 0,25° cũ trên CÙNG giai đoạn Test (ngày phát hành 2025-07-01 → 2026-11-13)", "",
          "| Khung | Mô hình | Tỉ lệ cháy | PR-AUC | Lift | PR cháy mới | Cảnh báo/ngày | km²/ngày | Precision | Recall |", "|---|---|---|---|---|---|---|---|---|---|"]
    o25 = r["old_025"]
    for h in WINDOWS:
        x = o25[h]
        L.append(f"| {h} | 0,25° M1_v5 | {x['base']:.2%} | {x['pr_auc']:.3f} | {x['lift']}× | {x['pr_new']:.3f} | {x['alerts_per_day']} | {x['km2_per_day']:,} | {x['precision']} | {x['recall']} |")
        t = r["test"][h]["overlap_025"]
        o = t["op"]
        L.append(f"| {h} | **0,1° {ch}** | {t['base']:.2%} | {t['pr_auc']:.3f} | {t['lift']}× | {t['pr_auc_new']:.3f} | {o['alerts_per_day']} | {o['km2_per_day']:,} | {o['precision']} | {o['recall']} |")
    t24 = r["test"]["24h"]["full"]
    L += ["", "### Tiêu chí bàn giao của gói vnfire (24h = lead 1, cùng định nghĩa nhãn)", "",
          "| Tiêu chí | Ngưỡng | v3 |", "|---|---|---|",
          f"| PR-AUC lead 1 có NWP (Test) | ≥ 0,207 | {t24['pr_auc']:.3f} {'✅' if t24['pr_auc'] >= 0.207 else '❌'} |",
          f"| Precision ở ngưỡng vận hành | ≥ 0,249 | {t24['op']['precision']:.3f} {'✅' if t24['op']['precision'] >= 0.249 else '❌'} |", "",
          "### Theo vùng (Test, khung 24h)", "", "| Vùng | Ô-ngày cháy | PR-AUC | Recall |", "|---|---|---|---|"]
    for name, x in r["test"]["24h"]["by_region"].items():
        L.append(f"| {name} | {x['positives']:,} | {x['pr_auc']:.3f} | {x['recall']} |")
    L += ["", "## 4. Kiểm lại bằng dự báo THẬT (lưu trữ Open-Meteo, 64 ô, Test)", "",
          "| Khung | Ô-ngày | Ô-ngày cháy | PR-AUC NWP mô phỏng | PR-AUC NWP thật | Precision · Recall (mô phỏng) | Precision · Recall (thật) | Tương quan |",
          "|---|---|---|---|---|---|---|---|"]
    for h, x in r["real_nwp"].items():
        s, q = x["simulated_nwp"], x["real_nwp"]
        L.append(f"| {h} | {x['rows']:,} | {x['positives']:,} | {s['pr_auc']:.3f} | **{q['pr_auc']:.3f}** | {s['precision']} · {s['recall']} | "
                 f"{q['precision']} · {q['recall']} | {x['corr_sim_real']} |")
    L.append("")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
