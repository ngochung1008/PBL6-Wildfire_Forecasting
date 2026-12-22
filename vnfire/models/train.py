"""Train the v4 models.

  fire_core : P(forest fire in cell on day T | info up to as-of t0), leads 1..90, no future information
  fire_nwp  : same, leads 1..7, + forecast weather of the target day (empirical forecast-error injection)
  rain_core : P(rain >= 1 mm on day T | info up to t0) — demonstrates the predictability limit of weather

Protocol: train 2012-03 .. 2023 (target days), early stopping + isotonic calibration + F1 thresholds on 2024
(natural distribution, per lead). Test (2025 ->) is never touched here.

Usage (Modal): see modal_apps/train_v4.py.  Local smoke test:
    python -m vnfire.models.train --quick
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from vnfire.config import MODELS_V4, RANDOM_SEED, RELEASE, TRAIN_END, TRAIN_LEADS, TRAIN_START, V4_INTERIM, VAL_END, VAL_START, NWP_MAX_LEAD
from vnfire.eval.metrics import best_f1_threshold, binary_report
from vnfire.features.samples import FeatureStore

LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.04,
    num_leaves=127,
    min_data_in_leaf=300,
    feature_fraction=0.6,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10.0,
    max_bin=255,
    metric=["average_precision", "binary_logloss"],
    first_metric_only=True,
    verbose=-1,
    seed=RANDOM_SEED,
)


# v5: cấu hình qua biến môi trường (mặc định = hành vi v4.2 + đặc trưng vùng v5). Chọn bằng thí nghiệm trên 2024,
# xem vnfire/models/experiments_v5.py và reports/v5/EXPERIMENTS.md.
#   VNFIRE_FEATURES        v4 | v5            bộ đặc trưng (v5 = v4 + 10 đặc trưng cấp vùng)
#   VNFIRE_REGION_WEIGHTS  0 | 0.5 ...        alpha của trọng số mẫu dương theo vùng (0 = tắt)
#   VNFIRE_LABEL           y | ext            nhãn huấn luyện (ext = mọi vệ tinh VIIRS, rừng + cây bụi thưa); val/test luôn nhãn gốc
#   VNFIRE_REGION_THR      1 = thêm ngưỡng F1 riêng cho 8 vùng (chọn trên val 2024) vào meta.json["region_thresholds"]
#   VNFIRE_RELEASE         tên bản phát hành ghi vào meta.json
def v5_config() -> dict:
    return {"features": os.environ.get("VNFIRE_FEATURES", "v5"),
            "region_weights": float(os.environ.get("VNFIRE_REGION_WEIGHTS", "0") or 0),
            "label": os.environ.get("VNFIRE_LABEL", "y"),
            "region_thr": os.environ.get("VNFIRE_REGION_THR", "0") == "1",
            "release": os.environ.get("VNFIRE_RELEASE", RELEASE)}


# v4.1: separate short-range (lead <= ROUTE_SPLIT) and long-range models for fire_core
ROUTE_SPLIT = 14
SHORT_LEADS = (1, 2, 3, 4, 5, 6, 7, 10, 14)
LONG_LEADS = (14, 21, 30, 45, 60, 75, 90)  # 14 also trained here for a smooth hand-over; served by the short model
CORE_CONFIGS = {
    "base": LGB_PARAMS,  # v4.0 settings
    "regularised": dict(LGB_PARAMS, learning_rate=0.02, num_leaves=63, min_data_in_leaf=2000, feature_fraction=0.45,
                        lambda_l2=50.0, min_gain_to_split=0.0, extra_trees=True),
}


def _log(msg: str) -> None:
    print(f"[train {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_lgb(Xtr, ytr, wtr, Xva, yva, wva, names, rounds: int, threads: int, params: dict | None = None) -> lgb.Booster:
    params = dict(params or LGB_PARAMS, num_threads=threads)
    dtr = lgb.Dataset(Xtr, label=ytr, weight=wtr, feature_name=names, free_raw_data=True)
    dva = lgb.Dataset(Xva, label=yva, weight=wva, feature_name=names, reference=dtr, free_raw_data=True)
    return lgb.train(
        params,
        dtr,
        num_boost_round=rounds,
        valid_sets=[dva],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)],
    )


def calibrate_per_lead(
    store: FeatureStore, booster: lgb.Booster, leads, target: str, nwp_fn=None, cell_stride: int = 1, cols=None
) -> tuple[dict, dict, dict]:
    calib, thr, rep = {}, {}, {}
    for k in leads:
        rows = store.full_grid_rows(VAL_START, VAL_END, int(k), target=target)
        if cell_stride > 1:
            m = rows["cell"] % cell_stride == 0
            rows = {kk: v[m] for kk, v in rows.items()}
        nwp = nwp_fn(rows) if nwp_fn else None
        X = store.make_X(rows["t0"], rows["cell"], rows["lead"], nwp=nwp)
        if cols is not None:
            X = X[:, cols]
        p = booster.predict(X, num_threads=0)
        y = rows["y"]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        pc = iso.predict(p)
        t = best_f1_threshold(y, pc)
        calib[int(k)] = iso
        thr[int(k)] = float(t)
        rep[int(k)] = binary_report(y, pc, t)
        if target == "fire" and v5_config()["region_thr"]:
            from vnfire.regions import REGION_NAMES

            reg = store.region[rows["cell"]]
            rt = {}
            for ri, rn in enumerate(REGION_NAMES):
                m = reg == ri
                # vùng quá ít cháy trên val -> giữ ngưỡng toàn quốc (tránh ngưỡng nhiễu)
                rt[rn] = float(best_f1_threshold(y[m], pc[m])) if y[m].sum() >= 200 else float(t)
            rep[int(k)]["region_thresholds"] = rt
        _log(f"  val lead={k:>2}: PR-AUC={rep[int(k)]['pr_auc']} F1={rep[int(k)]['f1']} (n={len(y):,})")
        del X, p
        gc.collect()
    return calib, thr, rep


def main(out_dir: Path = MODELS_V4, neg_rate: float = 0.03, rounds: int = 4000, quick: bool = False, skip_nwp: bool = False) -> None:
    t_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count() or 8
    store = FeatureStore()
    _log(f"feature store: {len(store.dates)} days x {store.n_cells} cells, {len(store.state_names)} state features")
    leads = TRAIN_LEADS if not quick else (1, 3, 7, 30)
    if quick:
        rounds = 150
    meta: dict = {"feature_names": {}, "thresholds": {}, "val_reports": {}, "train_rows": {}, "best_iteration": {},
                  "leads": list(leads), "splits": {"train": [str(TRAIN_START), str(TRAIN_END)], "val": [str(VAL_START), str(VAL_END)]}}
    calibrators: dict = {}

    # ------------------------------------------------------------------ fire_core (v4.1: short + long models)
    # One model for leads 1..90 (v4.0) learnt mostly the target-day climatology (most rows are long leads) and stopped
    # after 79 trees; it lost to the specialised 24-72 h v3 model. v4.1 trains a short-range model (leads <= 14) and a
    # long-range model (leads > 14), each choosing between two LightGBM configurations by natural-distribution PR-AUC
    # on 2024 (val). Test (2025 ->) is never used for any choice.
    cfg5 = v5_config()
    meta["v5_config"] = cfg5
    _log(f"v5 config: {cfg5}")
    from vnfire.models.experiments_v5 import feature_subset, region_pos_weights

    names_all = store.feature_names()
    names = feature_subset(store, cfg5["features"])
    cols = np.array([names_all.index(n) for n in names])
    pos_factor = region_pos_weights(store, cfg5["region_weights"]) if cfg5["region_weights"] > 0 else None
    if cfg5["label"] == "ext":
        store.y_fire_ext = np.load(store.feat_dir / "y_fire_ext.npy")

    def train_sample(*a, **k):
        y0 = store.y_fire
        if cfg5["label"] == "ext":
            store.y_fire = store.y_fire_ext
        try:
            out = store.sample(*a, **k)
        finally:
            store.y_fire = y0
        if pos_factor is not None:
            pos = out["y"] > 0
            out["w"] = out["w"].copy()
            out["w"][pos] *= pos_factor[out["cell"][pos]]
        return out

    (out_dir / "fire_core.txt").unlink(missing_ok=True)  # v4.0 single model (kept in the v4_0 snapshot)
    if quick:
        parts = {"fire_core_s": (1, 3, 7), "fire_core_l": (14, 30)}
    else:
        parts = {"fire_core_s": SHORT_LEADS, "fire_core_l": LONG_LEADS}
    calib_core, thr_core, rep_core = {}, {}, {}
    meta["model_selection"] = {}
    tr = va = None
    for part, pleads in parts.items():
        serve = [k for k in pleads if (k <= ROUTE_SPLIT) == (part == "fire_core_s")]
        nr = neg_rate * (1.7 if part == "fire_core_s" else 1.0)
        ptr = train_sample(TRAIN_START, TRAIN_END, pleads, nr, "fire", seed=1)
        pva = store.sample(VAL_START, VAL_END, pleads, min(1.0, nr * 2), "fire", seed=2)
        _log(f"{part} leads={list(pleads)} rows: train={len(ptr['y']):,} (pos={int(ptr['y'].sum()):,}), val={len(pva['y']):,}")
        Xtr = store.make_X(ptr["t0"], ptr["cell"], ptr["lead"])[:, cols]
        Xva = store.make_X(pva["t0"], pva["cell"], pva["lead"])[:, cols]
        best = None
        for cfg_name, cfg in CORE_CONFIGS.items():
            b = fit_lgb(Xtr, ptr["y"], ptr["w"], Xva, pva["y"], pva["w"], names, rounds, threads, params=cfg)
            c, t, r = calibrate_per_lead(store, b, serve, "fire", cols=cols)
            score = float(sum(r[k]["pr_auc"] for k in r) / len(r))
            meta["model_selection"][f"{part}/{cfg_name}"] = {"val_mean_pr_auc": round(score, 5), "best_iter": int(b.best_iteration)}
            _log(f"{part} config={cfg_name}: best_iter={b.best_iteration} val mean PR-AUC={score:.5f}")
            if best is None or score > best[0]:
                best = (score, cfg_name, b, c, t, r)
        score, cfg_name, bst, c, t, r = best
        del Xtr, Xva
        gc.collect()
        bst.save_model(str(out_dir / f"{part}.txt"))
        imp = pd.DataFrame({"feature": names, "gain": bst.feature_importance("gain")}).sort_values("gain", ascending=False)
        imp.to_csv(out_dir / f"{part}_importance.csv", index=False)
        if part == "fire_core_s":
            imp.to_csv(out_dir / "fire_core_importance.csv", index=False)
        _log(f"{part}: chose {cfg_name} (val mean PR-AUC {score:.5f}); top features: {imp.head(10)['feature'].tolist()}")
        calib_core.update(c)
        thr_core.update(t)
        rep_core.update(r)
        meta["feature_names"][part] = names
        meta["train_rows"][part] = int(len(ptr["y"]))
        meta["best_iteration"][part] = int(bst.best_iteration)
        meta["model_selection"][part] = cfg_name
        if part == "fire_core_s":
            tr, va = ptr, pva  # re-used by fire_nwp (leads <= 7)
        else:
            del ptr, pva
        gc.collect()
    calibrators["fire_core"], meta["thresholds"]["fire_core"], meta["val_reports"]["fire_core"] = calib_core, thr_core, rep_core
    meta["feature_names"]["fire_core"] = names
    meta["routes"] = {"fire_core": [[ROUTE_SPLIT, "fire_core_s"], [90, "fire_core_l"]]}
    meta["leads"] = sorted({int(k) for v in parts.values() for k in v})

    # ------------------------------------------------------------------ fire_nwp
    pools_path = V4_INTERIM / "nwp" / "error_pools_2024.parquet"
    if not skip_nwp and pools_path.is_file():
        from vnfire.features.nwp_error import ErrorInjector
        from vnfire.features.nwp_features import inject_nwp

        inj = ErrorInjector(pd.read_parquet(pools_path), seed=11)
        nleads = tuple(k for k in (SHORT_LEADS if not quick else (1, 3, 7)) if k <= NWP_MAX_LEAD)
        m_tr = tr["lead"] <= NWP_MAX_LEAD
        m_va = va["lead"] <= NWP_MAX_LEAD
        trn = {k: v[m_tr] for k, v in tr.items()}
        van = {k: v[m_va] for k, v in va.items()}
        from vnfire.features.samples import NWP_FEATURES

        names_n_all = store.feature_names(with_nwp=True)
        names_n = [n for n in names_n_all if n in names or n in NWP_FEATURES]
        cols_n = np.array([names_n_all.index(n) for n in names_n])
        Xtr = store.make_X(trn["t0"], trn["cell"], trn["lead"], nwp=inject_nwp(store, trn["t0"], trn["cell"], trn["lead"], inj))[:, cols_n]
        Xva = store.make_X(van["t0"], van["cell"], van["lead"], nwp=inject_nwp(store, van["t0"], van["cell"], van["lead"], inj))[:, cols_n]
        _log(f"fire_nwp rows: train={len(trn['y']):,}, val={len(van['y']):,}")
        bst_n = fit_lgb(Xtr, trn["y"], trn["w"], Xva, van["y"], van["w"], names_n, rounds, threads)
        del Xtr, Xva
        gc.collect()
        bst_n.save_model(str(out_dir / "fire_nwp.txt"))
        pd.DataFrame({"feature": names_n, "gain": bst_n.feature_importance("gain")}).sort_values("gain", ascending=False).to_csv(
            out_dir / "fire_nwp_importance.csv", index=False)
        nwp_fn = lambda rows: inject_nwp(store, rows["t0"], rows["cell"], rows["lead"], ErrorInjector(pd.read_parquet(pools_path), seed=12))  # noqa: E731
        c, t, r = calibrate_per_lead(store, bst_n, nleads, "fire", nwp_fn=nwp_fn, cols=cols_n)
        calibrators["fire_nwp"], meta["thresholds"]["fire_nwp"], meta["val_reports"]["fire_nwp"] = c, t, r
        meta["feature_names"]["fire_nwp"] = names_n
        meta["best_iteration"]["fire_nwp"] = int(bst_n.best_iteration)
        meta["nwp_error_summary"] = inj.summary.to_dict(orient="records")
    else:
        _log("fire_nwp skipped (no error pools yet)")
    del tr, va
    gc.collect()

    # ------------------------------------------------------------------ rain_core
    rtr = store.sample(TRAIN_START, TRAIN_END, leads, 0.012, "rain", seed=3, pos_rate=0.012)
    rva = store.sample(VAL_START, VAL_END, leads, 0.03, "rain", seed=4, pos_rate=0.03)
    _log(f"rain_core rows: train={len(rtr['y']):,}, val={len(rva['y']):,}")
    Xtr = store.make_X(rtr["t0"], rtr["cell"], rtr["lead"])[:, cols]
    Xva = store.make_X(rva["t0"], rva["cell"], rva["lead"])[:, cols]
    bst_r = fit_lgb(Xtr, rtr["y"], rtr["w"], Xva, rva["y"], rva["w"], names, min(rounds, 1500), threads)
    del Xtr, Xva
    gc.collect()
    bst_r.save_model(str(out_dir / "rain_core.txt"))
    c, t, r = calibrate_per_lead(store, bst_r, leads, "rain", cell_stride=7, cols=cols)
    calibrators["rain_core"], meta["thresholds"]["rain_core"], meta["val_reports"]["rain_core"] = c, t, r
    meta["feature_names"]["rain_core"] = names
    meta["best_iteration"]["rain_core"] = int(bst_r.best_iteration)

    if cfg5["region_thr"]:
        meta["region_thresholds"] = {
            m: {str(k): v.pop("region_thresholds") for k, v in meta["val_reports"][m].items() if "region_thresholds" in v}
            for m in ("fire_core", "fire_nwp") if m in meta["val_reports"]
        }
    joblib.dump(calibrators, out_dir / "calibrators.joblib")
    from vnfire.models.forecaster import export_calibrators

    export_calibrators(calibrators, out_dir)  # version-independent copy, served first
    meta["release"] = cfg5["release"]
    meta["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    meta["trained_at_vn"] = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _log(f"done in {meta['elapsed_s']}s -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--neg-rate", type=float, default=0.03)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--skip-nwp", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(Path(a.out) if a.out else MODELS_V4, a.neg_rate, a.rounds, a.quick, a.skip_nwp)
