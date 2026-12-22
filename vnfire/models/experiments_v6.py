"""v6 Chặng C1: bộ thí nghiệm X0–X6 (reports/v6/STAGE_B_PLAN.md mục 4). Code v5 không đổi.

Khác v5 (experiments_v5 dùng mô hình fire_core không dự báo thời tiết): v6 thí nghiệm trên đúng LOẠI mô hình đang phục vụ
ở lead 1 — fire_nwp (đặc trưng lõi + thời tiết dự báo của ngày mục tiêu, sai số Open-Meteo bốc mẫu), tham số LGB_PARAMS
như train.py, huấn luyện lead 1–3, chấm lead 1. Giao thức:
  * train: ngày mục tiêu 2012-03 → 2023-12-31 (assert trong code)
  * val 2024: dừng sớm + đo để CHỌN (toàn lưới 2.793 ô × 366 ngày, sai số NWP bốc mẫu seed 99 như evaluate.py / Chặng B)
  * test 2025+: dự báo được tính và lưu NIÊM PHONG ({name}_test_sealed.npz), không tính chỉ số, không in ra.
    Chỉ mở cho bản thắng (và đối chứng) SAU khi đã chọn xong trên val (scripts/v6_select.py --open-test).

Biến thể (một thay đổi mỗi lần so với X0):
  X0_v5base      v5.0: đặc trưng v5, trọng số dương theo vùng alpha 0,5
  X0b_v42ref     v4.2: đặc trưng v4, không trọng số vùng (mốc tham chiếu cùng giao thức)
  X1_alpha025    alpha 0,25
  X1b_alpha0     alpha 0 (bỏ trọng số vùng)
  X2_regseason   + 6 đặc trưng mùa đốt của vùng (v6_features.REGSEASON)
  X3_extreme     + 6 đặc trưng số ngày cực trị (v6_features.EXTREME)
  X4_newspec     chỉ học (và chấm) ô-ngày chưa cháy ở t0, t0−1 → đầu vào cho stacking (S1/S2, chạy ở máy)
  X5_nwpregion   sai số NWP bốc theo vùng (huấn luyện) + 2 đặc trưng RMSE vùng; chấm cả 2 cách bốc sai số
  X6_combo       cấu hình truyền qua JSON (gộp các thay đổi thắng)
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vnfire.config import TEST_START, TRAIN_END, TRAIN_START, V4_INTERIM, VAL_END, VAL_START
from vnfire.features.samples import NWP_FEATURES, FeatureStore

EXPERIMENTS_V6: dict[str, dict] = {
    "X0_v5base": {"features": "v5", "alpha": 0.5, "extra": [], "inj": "global", "subset": "all"},
    "X0b_v42ref": {"features": "v4", "alpha": 0.0, "extra": [], "inj": "global", "subset": "all"},
    "X1_alpha025": {"features": "v5", "alpha": 0.25, "extra": [], "inj": "global", "subset": "all"},
    "X1b_alpha0": {"features": "v5", "alpha": 0.0, "extra": [], "inj": "global", "subset": "all"},
    "X2_regseason": {"features": "v5", "alpha": 0.5, "extra": ["regseason"], "inj": "global", "subset": "all"},
    "X3_extreme": {"features": "v5", "alpha": 0.5, "extra": ["extreme"], "inj": "global", "subset": "all"},
    "X4_newspec": {"features": "v5", "alpha": 0.5, "extra": [], "inj": "global", "subset": "new"},
    "X5_nwpregion": {"features": "v5", "alpha": 0.5, "extra": ["nwprmse"], "inj": "region", "subset": "all"},
}
EXP_LEADS = (1, 2, 3)
EVAL_LEAD = 1
EVAL_SEED = 99      # = evaluate.py, Chặng B
POOLS = V4_INTERIM / "nwp" / "error_pools_2024.parquet"


def _log(msg: str) -> None:
    print(f"[v6 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cell_region_by_idx(store) -> np.ndarray:
    ci = store.grid["cell_idx"].to_numpy()
    out = np.zeros(int(ci.max()) + 1, np.int64)
    out[ci] = store.region
    return out


def make_injector(kind: str, store, pools: pd.DataFrame, seed: int):
    from vnfire.features.nwp_error import ErrorInjector
    from vnfire.features.v6_features import RegionInjector

    if kind == "region":
        return RegionInjector(pools, cell_region_by_idx(store), seed=seed)
    return ErrorInjector(pools, seed=seed)


class Builder:
    """X = [đặc trưng lõi (bộ v4/v5) + NWP của ngày mục tiêu + cột v6]."""

    def __init__(self, store: FeatureStore, cfg: dict, pools: pd.DataFrame):
        from vnfire.features.v6_features import V6Extras
        from vnfire.models.experiments_v5 import feature_subset

        self.store = store
        core = feature_subset(store, cfg["features"])
        self.all_n = store.feature_names(with_nwp=True)
        self.base_names = [n for n in self.all_n if n in core or n in NWP_FEATURES]
        self.cols = np.array([self.all_n.index(n) for n in self.base_names])
        self.extra = V6Extras(store, cfg["extra"], pools=pools, cell_region=cell_region_by_idx(store))
        self.names = self.base_names + self.extra.names()

    def X(self, t0, cell, lead, inj) -> np.ndarray:
        from vnfire.features.v6_features import inject_nwp_any

        nwp = inject_nwp_any(self.store, t0, cell, lead, inj)
        Xb = self.store.make_X(t0, cell, lead, nwp=nwp)[:, self.cols]
        Xe = self.extra.make(t0, cell, lead)
        return np.hstack([Xb, Xe]) if Xe.shape[1] else Xb


def fresh_mask(store, t0, cell) -> np.ndarray:
    """Ô chưa cháy ở t0 và t0−1 (định nghĩa 'cháy mới bùng' của Chặng B)."""
    y = store.y_fire
    return (y[np.maximum(t0, 0), cell] == 0) & (y[np.maximum(t0 - 1, 0), cell] == 0)


def train_rows(store, cfg: dict, quick: bool, seed_tr: int = 1, seed_va: int = 2):
    from vnfire.models.experiments_v5 import region_pos_weights

    nr = 0.03 * 1.7  # = fire_core_s / fire_nwp của train.py
    tr = store.sample(TRAIN_START, TRAIN_END, EXP_LEADS, nr, "fire", seed=seed_tr)
    va = store.sample(VAL_START, VAL_END, EXP_LEADS, min(1.0, nr * 2), "fire", seed=seed_va)
    # chặn rò rỉ: ngày mục tiêu của dòng huấn luyện ≤ 2023-12-31, của dòng dừng sớm thuộc 2024
    T_tr = store.dates[0] + pd.to_timedelta(tr["t0"] + tr["lead"], unit="D")
    T_va = store.dates[0] + pd.to_timedelta(va["t0"] + va["lead"], unit="D")
    assert T_tr.max() <= pd.Timestamp(TRAIN_END) and T_tr.min() >= pd.Timestamp(TRAIN_START), (T_tr.min(), T_tr.max())
    assert T_va.min() >= pd.Timestamp(VAL_START) and T_va.max() <= pd.Timestamp(VAL_END), (T_va.min(), T_va.max())
    if cfg["subset"] == "new":
        tr = {k: v[fresh_mask(store, tr["t0"], tr["cell"])] for k, v in tr.items()}
        va = {k: v[fresh_mask(store, va["t0"], va["cell"])] for k, v in va.items()}
    if quick:
        keep = np.random.default_rng(0).random(len(tr["y"])) < 0.15
        tr = {k: v[keep] for k, v in tr.items()}
    tr["w"] = tr["w"].copy()
    if cfg["alpha"] > 0:
        f = region_pos_weights(store, cfg["alpha"])  # chỉ dùng nhãn năm huấn luyện
        pos = tr["y"] > 0
        tr["w"][pos] *= f[tr["cell"][pos]]
    return tr, va


def grid_rows(store, a, b) -> dict:
    rows = store.full_grid_rows(a, b, EVAL_LEAD)
    t0 = rows["T"] - EVAL_LEAD
    rows["ongoing"] = ~fresh_mask(store, t0, rows["cell"])
    rows["region"] = store.region[rows["cell"]]
    return rows


def predict(builder: Builder, booster, rows: dict, inj, chunk: int = 200_000) -> np.ndarray:
    out = np.empty(len(rows["t0"]), np.float32)
    for i in range(0, len(out), chunk):
        sl = slice(i, i + chunk)
        X = builder.X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl], inj)
        out[sl] = booster.predict(X, num_threads=0)
        del X
    return out


def quick_metrics(rows: dict, p: np.ndarray, n_cells: int) -> dict:
    """Chỉ để theo dõi log; chỉ số chọn mô hình tính lại ở máy (scripts/v6_select.py)."""
    from sklearn.metrics import average_precision_score

    from vnfire.regions import REGION_NAMES

    y = rows["y"].astype(bool)
    rank = pd.DataFrame({"T": rows["T"], "p": p}).groupby("T")["p"].rank(ascending=False, method="first").to_numpy()
    new = y & ~rows["ongoing"]
    out = {"pr_auc": round(float(average_precision_score(y, p)), 4)}
    for k in (1, 2, 5, 10):
        top = rank <= int(k / 100 * n_cells)
        out[f"recall_top{k}"] = round(float(top[y].mean()), 4)
        out[f"recall_top{k}_new"] = round(float(top[new].mean()), 4)
    top5 = rank <= int(0.05 * n_cells)
    out["recall_top5_by_region"] = {REGION_NAMES[r]: round(float(top5[y & (rows["region"] == r)].mean()), 4)
                                    for r in range(len(REGION_NAMES)) if (y & (rows["region"] == r)).any()}
    return out


def run_one(name: str, out_dir: Path, cfg: dict | None = None, quick: bool = False, with_test: bool = True) -> dict:
    import lightgbm as lgb

    from vnfire.models.train import LGB_PARAMS

    t_all = time.perf_counter()
    cfg = dict(cfg or EXPERIMENTS_V6[name])
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count() or 8
    store = FeatureStore()
    pools = pd.read_parquet(POOLS)
    builder = Builder(store, cfg, pools)
    _log(f"{name}: cfg={cfg} features={len(builder.names)} (v6 extra {builder.extra.names()})")
    sd = int(cfg.get("seed", 0))  # 0 = seed mặc định (như X0); khác 0 = đo nhiễu huấn luyện
    tr, va = (train_rows(store, cfg, quick, seed_tr=sd, seed_va=sd + 1) if sd else train_rows(store, cfg, quick))
    inj_tr = make_injector(cfg["inj"], store, pools, seed=11 + sd)  # = train.py (seed 11)
    Xtr = builder.X(tr["t0"], tr["cell"], tr["lead"], inj_tr)
    Xva = builder.X(va["t0"], va["cell"], va["lead"], inj_tr)
    _log(f"train rows {len(tr['y']):,} (pos {int(tr['y'].sum()):,}) · val rows {len(va['y']):,}")
    params = dict(LGB_PARAMS, num_threads=threads, **({"seed": sd} if sd else {}))
    dtr = lgb.Dataset(Xtr, label=tr["y"], weight=tr["w"], feature_name=builder.names, free_raw_data=True)
    dva = lgb.Dataset(Xva, label=va["y"], weight=va["w"], feature_name=builder.names, reference=dtr, free_raw_data=True)
    bst = lgb.train(params, dtr, num_boost_round=300 if quick else 4000, valid_sets=[dva], valid_names=["val"],
                    callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(250)])
    del Xtr, Xva, dtr, dva, tr, va
    gc.collect()
    bst.save_model(str(out_dir / f"{name}.txt"))
    t_fit = time.perf_counter() - t_all
    _log(f"{name}: best_iter={bst.best_iteration} fit {t_fit:.0f}s")

    vrows = grid_rows(store, VAL_START, VAL_END)
    pv = predict(builder, bst, vrows, make_injector("global", store, pools, EVAL_SEED))
    saves = {"pv_raw": pv}
    res = {"name": name, "config": cfg, "leads_trained": list(EXP_LEADS), "eval_lead": EVAL_LEAD,
           "n_features": len(builder.names), "features_v6": builder.extra.names(), "best_iteration": int(bst.best_iteration),
           "val_glob": quick_metrics(vrows, pv, store.n_cells)}
    if cfg["inj"] == "region" or name.startswith("X0_"):  # X5 so với X0 dưới CÙNG cách bốc sai số theo vùng
        pvr = predict(builder, bst, vrows, make_injector("region", store, pools, EVAL_SEED))
        saves["pv_raw_reginj"] = pvr
        res["val_reginj"] = quick_metrics(vrows, pvr, store.n_cells)
    np.savez_compressed(out_dir / f"{name}_val.npz", T=vrows["T"].astype(np.int16), cell=vrows["cell"].astype(np.int16),
                        y=vrows["y"].astype(bool), ongoing=vrows["ongoing"], **saves)
    imp = sorted(zip(builder.names, bst.feature_importance("gain")), key=lambda x: -x[1])
    tot = sum(g for _, g in imp) or 1.0
    res["top_features"] = [{"feature": f, "share": round(float(g / tot), 4)} for f, g in imp[:25]]
    res["v6_feature_share"] = round(float(sum(g for f, g in imp if f.startswith("v6_")) / tot), 4)
    res["elapsed_val_s"] = round(time.perf_counter() - t_all, 1)
    (out_dir / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"{name}: val {res['val_glob']['pr_auc']} PR-AUC, top5 {res['val_glob']['recall_top5']} · {res['elapsed_val_s']}s")
    if with_test:  # niêm phong: chỉ lưu dự báo thô, KHÔNG tính chỉ số test ở đây
        last = store.dates[np.nonzero(store.label_valid)[0].max()]
        trows = grid_rows(store, TEST_START, last)
        pt = predict(builder, bst, trows, make_injector("global", store, pools, EVAL_SEED))
        np.savez_compressed(out_dir / f"{name}_test_sealed.npz", T=trows["T"].astype(np.int16),
                            cell=trows["cell"].astype(np.int16), pt_raw=pt)
        res["test_sealed"] = f"{name}_test_sealed.npz ({len(pt):,} dòng, {TEST_START}→{last.date()})"
    res["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    (out_dir / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
