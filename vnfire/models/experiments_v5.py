"""Bước 1 của v5: thí nghiệm, mỗi thí nghiệm đổi MỘT thứ so với cấu hình v4.2, cùng giao thức.

Giao thức (giống train.py): huấn luyện ngày mục tiêu 2012-03 → 2023, dừng sớm + hiệu chỉnh isotonic + ngưỡng trên
2024 (validation). Tập test 2025→ chỉ dùng để BÁO CÁO, không dùng để chọn gì cả. Để tiết kiệm, thí nghiệm chỉ huấn luyện
lead 1–3 với cấu hình "regularised" (cấu hình v4.2 đã chọn) và chấm lead 1.

Biến thể:
  E0_base     v4.2 tái lập (đặc trưng v4, nhãn gốc)                              — mốc so sánh
  E1_regw     + trọng số dương theo vùng (vùng ít cháy được tăng trọng số, căn bậc hai)
  E2_regfeat  + 10 đặc trưng cấp vùng v5 (hoạt động cháy cả vùng, dị thường thời tiết so với vùng)
  E3_cond     mô hình "điều kiện": bỏ lịch sử cháy và khí hậu cháy của ô (chỉ thời tiết, nhiên liệu, con người, lịch)
  E4_extlabel đặc trưng v5 + huấn luyện trên nhãn mở rộng (mọi vệ tinh VIIRS, rừng + cây bụi thưa); chấm trên nhãn GỐC
  E5_v5_regw  đặc trưng v5 + trọng số theo vùng
Sau đó: trộn (stacking, hồi quy logistic khớp trên 2024) E3 với E0/E2; và 3 chính sách cảnh báo cho mọi biến thể.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from vnfire.config import TRAIN_END, TRAIN_START, VAL_END, VAL_START, TEST_START
from vnfire.eval.metrics import best_f1_threshold
from vnfire.features.samples import V5_FEATURES, FeatureStore
from vnfire.regions import REGION_NAMES

EXPERIMENTS: dict[str, dict] = {
    "E0_base": {"features": "v4", "weights": None, "label": "y"},
    "E1_regw": {"features": "v4", "weights": "region", "label": "y"},
    "E2_regfeat": {"features": "v5", "weights": None, "label": "y"},
    "E3_cond": {"features": "cond", "weights": None, "label": "y"},
    "E4_extlabel": {"features": "v5", "weights": None, "label": "ext"},
    "E5_v5_regw": {"features": "v5", "weights": "region", "label": "y"},
}
EXP_LEADS = (1, 2, 3)
EVAL_LEAD = 1


def _log(msg: str) -> None:
    print(f"[exp {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_fire_history(name: str) -> bool:
    """Đặc trưng mang thông tin lịch sử cháy (gần đây hoặc trung bình nhiều năm) của ô / lân cận / vùng."""
    n = name
    keys = ("ff_", "_ff", "anyf", "vall", "modis", "wild", "agro", "frp", "n_viirs", "n_modis", "region_ff", "d_ff",
            "d_nb1_ff", "d_persist", "d_season", "r_reg_ff7", "r_reg_vall7", "r_reg_clim_ff", "r_cell_vs_reg_clim")
    if n.startswith("T_clim") or n.startswith("t0_clim"):
        return not any(k in n for k in ("fwi", "rain"))
    return any(k in n for k in keys)


def feature_subset(store: FeatureStore, kind: str) -> list[str]:
    names = store.feature_names()
    if kind == "v4":
        return [n for n in names if n not in V5_FEATURES]
    if kind == "v5":
        return names
    if kind == "cond":
        return [n for n in names if not is_fire_history(n)]
    raise ValueError(kind)


def region_pos_weights(store: FeatureStore, alpha: float = 0.5) -> np.ndarray:
    """Hệ số nhân cho mẫu DƯƠNG theo vùng: (tỉ lệ cháy toàn quốc / tỉ lệ cháy vùng)^alpha, chuẩn hoá trung bình = 1
    trên các mẫu dương của tập huấn luyện. Chỉ dùng năm huấn luyện."""
    a, b = store.date_index(TRAIN_START), store.date_index(TRAIN_END)
    sel = np.zeros(len(store.dates), bool)
    sel[a:b + 1] = True
    sel &= store.label_valid
    Y = store.y_fire[sel] > 0
    rate_cell = Y.mean(axis=0)
    nat = Y.mean()
    rate_reg = np.array([rate_cell[m].mean() for m in store.region_members])
    f_reg = (nat / np.maximum(rate_reg, 1e-6)) ** alpha
    pos_per_reg = np.array([Y[:, m].sum() for m in store.region_members], dtype=np.float64)
    f_reg = f_reg / (np.sum(f_reg * pos_per_reg) / pos_per_reg.sum())
    return f_reg[store.region]  # theo ô


def _fit(store, cfg: dict, names_all: list[str], use: list[str], threads: int, quick: bool):
    import lightgbm as lgb

    from vnfire.models.train import CORE_CONFIGS

    idx = np.array([names_all.index(n) for n in use])
    nr = 0.03 * 1.7
    y_orig = store.y_fire
    if cfg["label"] == "ext":
        store.y_fire = store.y_fire_ext
    try:
        tr = store.sample(TRAIN_START, TRAIN_END, EXP_LEADS, nr, "fire", seed=1)
    finally:
        store.y_fire = y_orig
    va = store.sample(VAL_START, VAL_END, EXP_LEADS, min(1.0, nr * 2), "fire", seed=2)
    if quick:
        keep = np.random.default_rng(0).random(len(tr["y"])) < 0.15
        tr = {k: v[keep] for k, v in tr.items()}
    w = tr["w"].copy()
    if cfg["weights"] == "region":
        f = region_pos_weights(store)
        pos = tr["y"] > 0
        w[pos] *= f[tr["cell"][pos]]
    _log(f"train rows {len(tr['y']):,} (pos {int(tr['y'].sum()):,}), val rows {len(va['y']):,}, features {len(use)}")
    Xtr = store.make_X(tr["t0"], tr["cell"], tr["lead"])[:, idx]
    Xva = store.make_X(va["t0"], va["cell"], va["lead"])[:, idx]
    params = dict(CORE_CONFIGS["regularised"], num_threads=threads)
    dtr = lgb.Dataset(Xtr, label=tr["y"], weight=w, feature_name=use, free_raw_data=True)
    dva = lgb.Dataset(Xva, label=va["y"], weight=va["w"], feature_name=use, reference=dtr, free_raw_data=True)
    b = lgb.train(params, dtr, num_boost_round=300 if quick else 4000, valid_sets=[dva], valid_names=["val"],
                  callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(250)])
    del Xtr, Xva, dtr, dva, tr, va
    gc.collect()
    return b, idx


def _predict_rows(store, booster, idx, rows, chunk: int = 300_000) -> np.ndarray:
    out = np.empty(len(rows["t0"]), np.float32)
    for i in range(0, len(out), chunk):
        sl = slice(i, i + chunk)
        X = store.make_X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl], use_loyo=False)[:, idx]
        out[sl] = booster.predict(X, num_threads=0)
    return out


def eval_rows(store: FeatureStore, a, b) -> dict:
    rows = store.full_grid_rows(a, b, EVAL_LEAD)
    T, cell = rows["T"], rows["cell"]
    t0 = T - EVAL_LEAD
    rows["ongoing"] = (store.y_fire[np.maximum(t0, 0), cell] > 0) | (store.y_fire[np.maximum(t0 - 1, 0), cell] > 0)
    rows["region"] = store.region[cell]
    return rows


def _ap(y, p):
    return round(float(average_precision_score(y, p)), 4) if 0 < y.sum() < len(y) else None


def policy_alerts(rows: dict, p: np.ndarray, policy: dict, n_cells: int) -> np.ndarray:
    """Mặt nạ cảnh báo theo chính sách: national (một ngưỡng), regional (ngưỡng theo vùng),
    quota (CÙNG DIỆN TÍCH với national từng ngày: K_t = số ô vượt ngưỡng toàn quốc hôm đó, chia cho các vùng theo số
    đám cháy kỳ vọng Σp của vùng hôm đó (phương pháp số dư lớn nhất), mỗi vùng lấy k_r,t ô có p cao nhất)."""
    if policy["kind"] == "national":
        return p >= policy["thr"]
    if policy["kind"] == "regional":
        thr = np.asarray(policy["thr_by_region"], dtype=np.float32)[rows["region"]]
        return p >= thr
    if policy["kind"] == "quota":
        return quota_alerts(rows["T"], rows["region"], p, policy["thr"], int(rows["region"].max()) + 1)
    raise ValueError(policy["kind"])


def quota_alerts(T: np.ndarray, region: np.ndarray, p: np.ndarray, thr: float, n_reg: int) -> np.ndarray:
    import pandas as pd

    ut, ti = np.unique(T, return_inverse=True)
    K = np.bincount(ti, weights=(p >= thr).astype(np.float64), minlength=len(ut)).round().astype(np.int64)
    E = np.zeros((len(ut), n_reg))
    np.add.at(E, (ti, region), p.astype(np.float64))
    share = E / np.maximum(E.sum(axis=1, keepdims=True), 1e-12)
    raw = share * K[:, None]
    k = np.floor(raw).astype(np.int64)
    rem = K - k.sum(axis=1)
    order = np.argsort(-(raw - k), axis=1)
    for j in range(n_reg):  # phần dư: +1 cho các vùng có phần lẻ lớn nhất
        sel = rem > j
        k[np.nonzero(sel)[0], order[sel, j]] += 1
    rank = pd.DataFrame({"t": ti, "r": region, "p": p}).groupby(["t", "r"])["p"].rank(ascending=False, method="first").to_numpy()
    return rank <= k[ti, region]


def score(rows: dict, p: np.ndarray, alert: np.ndarray, n_cells: int) -> dict:
    y = rows["y"].astype(bool)
    n_days = len(np.unique(rows["T"]))
    tp = int((alert & y).sum())
    out = {
        "alerts_per_day": round(float(alert.sum() / n_days), 1),
        "precision": round(tp / max(int(alert.sum()), 1), 3),
        "recall": round(tp / max(int(y.sum()), 1), 3),
    }
    out["f1"] = round(2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-9), 3)
    new = y & ~rows["ongoing"]
    out["recall_new"] = round(float(alert[new].mean()), 3) if new.any() else None
    out["recall_by_region"] = {REGION_NAMES[r]: (round(float(alert[y & (rows["region"] == r)].mean()), 3)
                                                 if (y & (rows["region"] == r)).any() else None)
                               for r in range(len(REGION_NAMES))}
    out["alerts_per_day_by_region"] = {REGION_NAMES[r]: round(float(alert[rows["region"] == r].sum() / n_days), 1)
                                       for r in range(len(REGION_NAMES))}
    return out


def ranking(rows: dict, p: np.ndarray, n_cells: int) -> dict:
    import pandas as pd

    y = rows["y"].astype(bool)
    rank = pd.DataFrame({"T": rows["T"], "p": p}).groupby("T")["p"].rank(ascending=False, method="first").to_numpy()
    top5 = rank <= int(0.05 * n_cells)
    new = y & ~rows["ongoing"]
    return {
        "pr_auc": _ap(y, p),
        "pr_auc_new_only": _ap(y[~rows["ongoing"]], p[~rows["ongoing"]]),
        "recall_top5": round(float(top5[y].mean()), 3),
        "recall_top5_new": round(float(top5[new].mean()), 3),
        "pr_auc_by_region": {REGION_NAMES[r]: _ap(y[rows["region"] == r], p[rows["region"] == r])
                             for r in range(len(REGION_NAMES))},
    }


def policies_from_val(store: FeatureStore, vrows: dict, pv: np.ndarray) -> dict:
    y = vrows["y"].astype(bool)
    thr = float(best_f1_threshold(y, pv))
    thr_reg = []
    for r in range(len(REGION_NAMES)):
        m = vrows["region"] == r
        thr_reg.append(float(best_f1_threshold(y[m], pv[m])) if y[m].sum() >= 200 else thr)
    return {"national": {"kind": "national", "thr": thr},
            "regional": {"kind": "regional", "thr_by_region": thr_reg},
            "quota": {"kind": "quota", "thr": thr}}


def run_one(name: str, out_dir: Path, quick: bool = False) -> dict:
    t_all = time.perf_counter()
    cfg = EXPERIMENTS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count() or 8
    store = FeatureStore()
    if cfg["label"] == "ext":
        store.y_fire_ext = np.load(store.feat_dir / "y_fire_ext.npy")
    names_all = store.feature_names()
    use = feature_subset(store, cfg["features"])
    booster, idx = _fit(store, cfg, names_all, use, threads, quick)
    _log(f"{name}: best_iter={booster.best_iteration}")
    vrows = eval_rows(store, VAL_START, VAL_END)
    trows = eval_rows(store, TEST_START, store.dates[-1])
    pv_raw = _predict_rows(store, booster, idx, vrows)
    pt_raw = _predict_rows(store, booster, idx, trows)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(pv_raw, vrows["y"])
    pv, pt = iso.predict(pv_raw).astype(np.float32), iso.predict(pt_raw).astype(np.float32)
    pol = policies_from_val(store, vrows, pv)
    n = store.n_cells
    res = {"name": name, "config": cfg, "leads_trained": list(EXP_LEADS), "eval_lead": EVAL_LEAD, "n_features": len(use),
           "best_iteration": int(booster.best_iteration), "policies": pol,
           "val": {"ranking": ranking(vrows, pv, n)}, "test": {"ranking": ranking(trows, pt, n)},
           "test_period": [str(TEST_START), str(store.dates[-1].date())]}
    for k, pc in pol.items():
        res["val"][k] = score(vrows, pv, policy_alerts(vrows, pv, pc, n), n)
        res["test"][k] = score(trows, pt, policy_alerts(trows, pt, pc, n), n)
    imp = sorted(zip(use, booster.feature_importance("gain")), key=lambda x: -x[1])
    tot = sum(g for _, g in imp) or 1.0
    res["top_features"] = [{"feature": f, "share": round(float(g / tot), 4)} for f, g in imp[:20]]
    res["fire_history_share"] = round(float(sum(g for f, g in imp if is_fire_history(f)) / tot), 4)
    res["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    np.savez_compressed(out_dir / f"{name}_preds.npz", pv=pv, pt=pt, pv_raw=pv_raw, pt_raw=pt_raw)
    booster.save_model(str(out_dir / f"{name}.txt"))
    (out_dir / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"{name}: val PR-AUC {res['val']['ranking']['pr_auc']} · test PR-AUC {res['test']['ranking']['pr_auc']} · {res['elapsed_s']}s")
    return res


def stack(out_dir: Path, base: str, cond: str = "E3_cond") -> dict:
    """Trộn mô hình 'điều kiện' với mô hình chính: hồi quy logistic trên logit, khớp trên 2024, rồi isotonic."""
    from sklearn.linear_model import LogisticRegression

    store = FeatureStore()
    vrows = eval_rows(store, VAL_START, VAL_END)
    trows = eval_rows(store, TEST_START, store.dates[-1])
    a, c = np.load(out_dir / f"{base}_preds.npz"), np.load(out_dir / f"{cond}_preds.npz")
    lg = lambda x: np.log(np.clip(x, 1e-5, 1 - 1e-5) / (1 - np.clip(x, 1e-5, 1 - 1e-5)))  # noqa: E731
    Zv = np.c_[lg(a["pv_raw"]), lg(c["pv_raw"])]
    Zt = np.c_[lg(a["pt_raw"]), lg(c["pt_raw"])]
    lr = LogisticRegression(C=1.0, max_iter=500).fit(Zv, vrows["y"])
    sv, st = lr.predict_proba(Zv)[:, 1], lr.predict_proba(Zt)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(sv, vrows["y"])
    pv, pt = iso.predict(sv).astype(np.float32), iso.predict(st).astype(np.float32)
    pol = policies_from_val(store, vrows, pv)
    n = store.n_cells
    name = f"S_{base}+{cond}"
    res = {"name": name, "weights_logit": lr.coef_.ravel().round(4).tolist(), "intercept": float(lr.intercept_[0]),
           "policies": pol, "val": {"ranking": ranking(vrows, pv, n)}, "test": {"ranking": ranking(trows, pt, n)}}
    for k, pc in pol.items():
        res["val"][k] = score(vrows, pv, policy_alerts(vrows, pv, pc, n), n)
        res["test"][k] = score(trows, pt, policy_alerts(trows, pt, pc, n), n)
    (out_dir / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"{name}: val PR-AUC {res['val']['ranking']['pr_auc']} · test PR-AUC {res['test']['ranking']['pr_auc']}")
    return res
