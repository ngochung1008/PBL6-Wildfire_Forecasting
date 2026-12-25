"""Grid 0.1° v5U — daily run (local CPU): FIRMS NRT -> LU labels -> v5U forecast (tier A + tier B) -> verification.

    env/Scripts/python.exe ml_pipeline/06_grid010/28_g010_v5u_daily.py                 # as-of = last day of the weather cube
    env/Scripts/python.exe ml_pipeline/06_grid010/28_g010_v5u_daily.py --as-of 2026-12-10 --forecast openmeteo
    env/Scripts/python.exe ml_pipeline/06_grid010/28_g010_v5u_daily.py --verify-only
    env/Scripts/python.exe ml_pipeline/06_grid010/28_g010_v5u_daily.py --qa          # hindcast check of the inference code

Steps
  1. FIRMS VIIRS NRT, last 5 days, NOAA-20 + NOAA-21 (S-NPP ended 2026-11-02), FIRMS_MAP_KEY from .env -> NRT store
  2. rebuild the LU label + LU fire-history features (script 18) and the label-dependent v4 features (script 14)
  3. v5U forecast for the as-of day: 24/48/72h, tier A (operating point fp_v5 or f1) + tier B (40 zones)
     weather for t0+1..t0+3: 'openmeteo' = raw Open-Meteo forecast (operations), 'truth' = the cube's own weather
     (perfect forecast, hindcast only), 'auto' = truth when the cube already holds the three target days
  4. verification of every stored forecast whose target days now have LU labels -> verification_v5u.csv

Outputs: data/v5/predictions/<as_of>/{v5u_cells.parquet, v5u_summary.json}, data/v5/predictions/latest_v5u.json,
         data/v5/predictions/verification_v5u.csv

Limit (2026-12-23): the weather/feature cube ends 2026-12-10 (the ERA5-Land base cube that extends it is not in the repo),
so the as-of day cannot be later than the cube's last day until the weather extension is restored.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
import v5u_infer as V  # noqa: E402

PRED = ROOT / "data" / "v5" / "predictions"
VERIF = PRED / "verification_v5u.csv"
PY = sys.executable


def log(m: str) -> None:
    print(f"[v5u-daily {time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


# ----------------------------------------------------------------------------- 1-2: labels
def refresh_firms() -> str | None:
    from vnfire.ingest import firms

    raw = firms.fetch_nrt(day_range=5, sources={"VIIRS_NOAA20_NRT": "N20", "VIIRS_NOAA21_NRT": "N21"})
    nrt = firms.append_nrt(raw)
    return None if nrt is None or nrt.empty else str(pd.Timestamp(nrt["vn_date"].max()).date())


def rebuild_lu() -> None:
    env = dict(os.environ, G010_LABEL="lu", PYTHONIOENCODING="utf-8")
    for cmd in ([PY, str(HERE / "18_g010_build_lu_labels.py")], [PY, str(HERE / "14_g010_v4_build_features.py"), "--only", "hist,dist,blk"]):
        t = time.time()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise RuntimeError(f"{Path(cmd[1]).name} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        log(f"{Path(cmd[1]).name} ok ({time.time() - t:.0f}s)")


# ----------------------------------------------------------------------------- 3: forecast
def openmeteo_forecast(as_of: pd.Timestamp) -> tuple[dict[str, np.ndarray], str]:
    from vnfire.config import today_vn
    from vnfire.ingest import openmeteo_live as om

    past = int(np.clip((pd.Timestamp(today_vn()) - as_of).days + 4, 1, 92))
    dates, base = om.fetch_live(past_days=past, forecast_days=16)
    fc = om.daily_forecast_features(dates, base, as_of, 3)
    i0 = dates.get_loc(as_of)
    fc["srad"] = base["srad"][i0 + 1: i0 + 4]
    issued_late = as_of + pd.Timedelta(days=1) < pd.Timestamp(today_vn())
    return ({k: np.asarray(v, np.float32) for k, v in fc.items()},
            "Open-Meteo raw" + (" (target days already past: model analysis, not a true forecast)" if issued_late else " forecast"))


def issue(as_of: str | None, forecast: str, op: str) -> dict:
    m = V.V5U()
    S = m.S
    last = S.dates[-1]
    a = pd.Timestamp(as_of) if as_of else last
    if a > last:
        raise SystemExit(f"as-of {a.date()} is after the weather cube's last day {last.date()} -> extend the weather cube first")
    t0 = S.date_index(a)
    fc, src = None, None
    if forecast == "openmeteo" or (forecast == "auto" and t0 + 3 >= len(S.dates)):
        fc, src = openmeteo_forecast(a)
    df, info = m.predict(a, fc, op)
    if src:
        info["forecast_source"] = src
    nsens = np.load(ROOT / "data" / "v5" / "cube" / "labels_lu" / "n_sensor_label.npy")
    info.update({"issued_at_vn": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(timespec="minutes"), "model": "v5U (LightGBM U-cond + U-2018, U-Net u1 F5)",
                 "label_sensors_asof": int(nsens[t0]), "weather_cube_last_day": str(last.date())})
    out = PRED / str(a.date())
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "v5u_cells.parquet", index=False)
    for h in V.K:
        top = df[df["window"] == h].nlargest(15, "p_v5u")[["grid_id", "province", "lat", "lon", "p_v5u", "p_cal", "alert_A", "in_zone_B"]]
        info["windows"][h]["top15"] = top.round(4).to_dict(orient="records")
    txt = json.dumps(info, indent=1, ensure_ascii=False, default=str)
    (out / "v5u_summary.json").write_text(txt, encoding="utf-8")
    (PRED / "latest_v5u.json").write_text(txt, encoding="utf-8")
    log(f"as-of {a.date()} ({info['forecast_source']}): " + "; ".join(
        f"{h} A={w['alerts_A']} B={w['zones_B']} warned={w['warned_cells']}" for h, w in info["windows"].items()))
    return info


# ----------------------------------------------------------------------------- 4: verification
def score(m: "V.V5U", df: pd.DataFrame, t0: int, k: int) -> dict | None:
    S = m.S
    if t0 + k >= len(S.dates) or not all(bool(S.label_valid[t0 + j]) for j in range(1, k + 1)):
        return None
    y = np.zeros(S.n_cells, bool)
    for j in range(1, k + 1):
        y |= np.asarray(S.y_fire[t0 + j]) > 0
    d = df.sort_values("cell_idx")
    p, a, warned = d["p_v5u"].to_numpy(), d["alert_A"].to_numpy() > 0, d["warned"].to_numpy() > 0
    clean = m.clean_mask(t0)
    lab, n = ndimage.label(m.R.to2d(y & clean), structure=V.B3)
    hit = int((np.asarray(ndimage.maximum(m.R.to2d(m.R.dilate(warned, 1)), lab, np.arange(1, n + 1))) > 0).sum()) if n else 0
    tp, fp = int((a & y).sum()), int((a & ~y).sum())
    return {"fire_cells": int(y.sum()), "alerts_A": int(a.sum()), "tp": tp, "fp": fp, "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(int(y.sum()), 1), 4), "pr_auc": round(float(ap(y, p)), 4) if 0 < y.sum() < len(y) else None,
            "new_events": int(n), "new_events_warned": hit}


def verify() -> pd.DataFrame:
    m = V.V5U()
    old = pd.read_csv(VERIF) if VERIF.is_file() else pd.DataFrame(columns=["as_of", "window"])
    done = set(zip(old["as_of"].astype(str), old["window"].astype(str)))
    rows = []
    for d in sorted(p for p in PRED.iterdir() if p.is_dir() and (p / "v5u_cells.parquet").is_file()):
        todo = [h for h in V.K if (d.name, h) not in done]
        if not todo:
            continue
        df = pd.read_parquet(d / "v5u_cells.parquet")
        t0 = m.S.date_index(pd.Timestamp(d.name))
        for h in todo:
            r = score(m, df[df["window"] == h], t0, V.K[h])
            if r:
                rows.append({"as_of": d.name, "window": h, **r, "scored_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(timespec="minutes")})
    if rows:
        out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        out.to_csv(VERIF, index=False, encoding="utf-8")
        log(f"verification: +{len(rows)} (as-of, window) scored")
        return out
    log("verification: nothing new to score")
    return old


# ----------------------------------------------------------------------------- QA: hindcast vs the stored F5 evaluation run
def qa(op: str) -> dict:
    """Perfect-forecast hindcast over the post-gap days, pooled metrics, and agreement with the stored F5 run
    (which used simulated forecasts and the pre-NOAA-21 label -> compared on 2026-10-23..11-01 only)."""
    import pickle

    m = V.V5U()
    S = m.S
    days = [d for d in pd.date_range("2026-10-23", S.dates[-1] - pd.Timedelta(days=3)) if S.label_valid[S.date_index(d)]]
    res: dict = {"days": len(days), "first": str(days[0].date()), "last": str(days[-1].date()), "windows": {}}
    runs = V.G / "runs_v4screen_foldF5_lu"
    for h, k in V.K.items():
        P, Y, A, T, C = [], [], [], [], []
        for d in days:
            t0 = S.date_index(d)
            df, _ = m.predict(d, None, op)
            x = df[df["window"] == h].sort_values("cell_idx")
            y = np.zeros(S.n_cells, bool)
            for j in range(1, k + 1):
                y |= np.asarray(S.y_fire[t0 + j]) > 0
            P.append(x["p_v5u"].to_numpy()), Y.append(y), A.append(x["alert_A"].to_numpy() > 0), T.append(np.full(S.n_cells, t0)), C.append(np.arange(S.n_cells))
        p, y, a, t, c = (np.concatenate(v) for v in (P, Y, A, T, C))
        tp, fp = int((a & y).sum()), int((a & ~y).sum())
        r = {"pr_auc_lu": round(float(ap(y, p)), 4), "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(int(y.sum()), 1), 4),
             "alerts_day": round(float(a.sum() / len(days)), 1), "tp": tp, "fp": fp}
        st = pickle.loads((runs / f"A_new+blendU_{h}.pkl").read_bytes())["parts"]["eval"]
        ref = pd.DataFrame({"t0": st["t0"].astype(int), "cell": st["cell"].astype(int), "p_ref": st["p"]})
        cur = pd.DataFrame({"t0": t, "cell": c, "p": p, "y": y})
        mm = cur.merge(ref, on=["t0", "cell"])
        pre = mm[mm["t0"] < S.date_index(pd.Timestamp("2026-11-02"))]
        r["agreement_pre_nov2"] = {"rows": int(len(pre)), "spearman": round(float(pre["p"].rank().corr(pre["p_ref"].rank())), 4),
                                   "pr_auc_hindcast": round(float(ap(pre["y"], pre["p"])), 4), "pr_auc_stored_run": round(float(ap(pre["y"], pre["p_ref"])), 4)}
        res["windows"][h] = r
        log(f"QA {h}: {r}")
    (V.G / "g010_v5u_daily_qa.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--as-of", default=None)
    ap_.add_argument("--forecast", choices=("auto", "truth", "openmeteo"), default="auto")
    ap_.add_argument("--op", choices=("fp_v5", "f1"), default="fp_v5")
    ap_.add_argument("--no-firms", action="store_true")
    ap_.add_argument("--no-rebuild", action="store_true")
    ap_.add_argument("--verify-only", action="store_true")
    ap_.add_argument("--qa", action="store_true")
    a = ap_.parse_args()
    t = time.time()
    if a.qa:
        qa(a.op)
        return
    if not a.no_firms:
        log(f"FIRMS NRT (NOAA-20 + NOAA-21) last VN day: {refresh_firms()}")
    if not a.no_rebuild and not a.no_firms:
        rebuild_lu()
    if not a.verify_only:
        issue(a.as_of, a.forecast, a.op)
    verify()
    log(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
