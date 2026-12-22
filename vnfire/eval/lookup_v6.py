"""v6 Chặng D: tính sẵn "hindcast strict" lead 1–3 cho MỌI ô × ngày mục tiêu, phục vụ trang "Tra cứu vụ cháy".

Hindcast strict = như vnfire.eval.hindcast(strict=True) mà web đang dùng: mô hình fire_core (không dùng thời tiết dự
báo, vì không có lưu trữ dự báo trước 2024), use_loyo=False, đặc trưng chỉ đọc tại ngày as-of t0 = T − lead. make_X
chỉ chỉ mục hàng t0 của cube, nên chạy theo lô cho kết quả trùng với cắt dữ liệu vật lý sau t0 (kiểm tra:
tests/unit/test_lookup_v6.py so một ngày với hindcast(strict=True)).

Lưu (float16, hàng = ngày mục tiêu T từ T_START, cột = 2.793 ô):  p_{model}_l{lead}.npy
meta.json: ngày đầu/cuối, mô hình (release, thư mục), ngưỡng cảnh báo theo ô cho từng lead.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

T_START = "2012-03-01"  # = TRAIN_START (VIIRS S-NPP bắt đầu 20/01/2012; cube thời tiết từ 01/01/2011)
LEADS = (1, 2, 3)
_G: dict = {}


def _log(m: str) -> None:
    print(f"[lookup {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _work(args):
    a, b = args  # chỉ số ngày mục tiêu [a, b)
    if "models" not in _G:  # nạp mô hình TRONG tiến trình con: cha không khởi tạo OpenMP trước fork (libgomp treo)
        from vnfire.models.forecaster import Forecaster

        _G["models"] = {k: Forecaster(d).bind(_G["store"]) for k, d in _G["model_dirs"].items()}
    store, models = _G["store"], _G["models"]
    n = store.n_cells
    out = {}
    for k in LEADS:
        T = np.arange(a, b)
        TT, CC = np.meshgrid(T, np.arange(n), indexing="ij")
        t0 = TT.ravel() - k
        X = store.make_X(t0, CC.ravel(), np.full(t0.size, k), use_loyo=False)
        for name, fc in models.items():
            out[(name, k)] = fc.predict("fire_core", X, k).reshape(len(T), n).astype(np.float16)
        del X
    return a, out


def precompute(model_dirs: dict[str, Path], out_dir: Path, workers: int = 8, t_end: str | None = None,
               soft_limit_s: float = 48 * 60, t_start: str = T_START) -> dict:
    from vnfire.features.samples import FeatureStore
    from vnfire.models.forecaster import Forecaster
    from vnfire.regions import region_names_of

    t_all = time.time()
    store = FeatureStore()
    _G.clear()
    _G.update(store=store, model_dirs=model_dirs)  # KHÔNG nạp LightGBM ở tiến trình cha trước khi fork
    models = list(model_dirs)
    a0 = store.date_index(t_start)
    b0 = len(store.dates) if t_end is None else store.date_index(t_end) + 1
    assert a0 - max(LEADS) >= 0
    n_days, n = b0 - a0, store.n_cells
    arrs = {(m, k): np.lib.format.open_memmap(out_dir / f"p_{m}_l{k}.npy", mode="w+", dtype=np.float16, shape=(n_days, n))
            for m in models for k in LEADS}
    # mới → cũ: nếu chạm hạn mềm thì giữ được đoạn liên tục gần đây nhất (test, val, rồi các năm train)
    chunks = [(a, min(a + 30, b0)) for a in range(a0, b0, 30)][::-1]
    _log(f"{n_days} ngày × {n} ô × {len(LEADS)} lead × {len(models)} mô hình, {len(chunks)} khối, {workers} tiến trình")
    ctx = mp.get_context("fork")
    done, a_done = 0, b0
    pool = ctx.Pool(workers)
    try:
        for a, out in pool.imap(_work, chunks):  # có thứ tự → đoạn đã xong luôn liên tục
            for key, v in out.items():
                arrs[key][a - a0:a - a0 + v.shape[0]] = v
            done, a_done = done + 1, a
            if done % 5 == 0 or done == 1:
                _log(f"  {done}/{len(chunks)} khối, tới {store.dates[a].date()} ({time.time() - t_all:.0f}s)")
            if time.time() - t_all > soft_limit_s:
                _log(f"  hạn mềm {soft_limit_s:.0f}s: dừng, giữ {store.dates[a].date()} → cuối")
                break
    finally:
        pool.terminate()
        pool.join()
    for v in arrs.values():
        v.flush()
    if a_done > a0:  # cắt bỏ phần đầu chưa tính
        for (m, k), v in arrs.items():
            part = np.array(v[a_done - a0:])
            np.save(out_dir / f"p_{m}_l{k}.tmp.npy", part)
        arrs.clear()
        for m in model_dirs:
            for k in LEADS:
                (out_dir / f"p_{m}_l{k}.tmp.npy").replace(out_dir / f"p_{m}_l{k}.npy")
        a0, n_days = a_done, b0 - a_done
    from vnfire.models.forecaster import Forecaster

    models = {k: Forecaster(d).bind(store) for k, d in model_dirs.items()}  # sau khi pool đã đóng
    regions = region_names_of(store.grid)
    meta = {"t_start": str(store.dates[a0].date()), "t_end": str(store.dates[b0 - 1].date()), "n_days": n_days,
            "n_cells": n, "leads": list(LEADS), "dtype": "float16", "model": "fire_core (không dùng dự báo thời tiết)",
            "use_loyo": False, "strict_equivalent": True,
            "grid_ids": store.grid["grid_id"].astype(str).tolist(),
            "models": {m: {"release": fc.meta.get("release"), "trained_at_vn": fc.meta.get("trained_at_vn"),
                           "dir": str(model_dirs[m]),
                           "thresholds": {str(k): np.round(fc.thresholds_for("fire_core", k, regions), 6).tolist()
                                          for k in LEADS}}
                       for m, fc in models.items()},
            "splits": {"train": ["2012-03-01", "2023-12-31"], "val": ["2024-01-01", "2024-12-31"], "test_from": "2025-01-01"},
            "elapsed_s": round(time.time() - t_all)}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    _log(f"xong {meta['elapsed_s']}s")
    return meta


def weather_arrays(out_dir: Path, t_start: str = T_START) -> dict:
    """Ở máy ($0): trạng thái thời tiết/cháy của cube tại các ngày (cùng trục hàng với p_*), float16 — dùng để giải thích
    'vì sao điểm cao/thấp' ở ngày as-of. Hàng i = ngày T_START + i (trang tra cứu đọc hàng của ngày as-of = T − lead)."""
    from vnfire.features.cube import FEAT_DIR

    dates = pd.DatetimeIndex(np.load(FEAT_DIR / "dates.npy"))
    a = int((pd.Timestamp(t_start) - dates[0]).days) - max(LEADS)  # thêm 3 ngày đầu để có as-of của T_START
    sizes = {}
    for v in ("fwi", "nesterov_log", "dry_days", "rh_min", "wind_max", "t_max", "rain24", "ff_7d", "fwi_7d_z",
              "days_since_ff", "nb1_ff_7d"):
        A = np.load(FEAT_DIR / f"{v}.npy", mmap_mode="r")[a:]
        np.save(out_dir / f"w_{v}.npy", np.asarray(A, dtype=np.float16))
        sizes[v] = A.shape
    clim = np.load(FEAT_DIR / "clim" / "clim_ff.npy").astype(np.float32)  # (366, cells), 2012–2023 (chỉ năm huấn luyện)
    np.save(out_dir / "clim_ff.npy", clim)
    info = {"w_start": str(dates[a].date()), "w_end": str(dates[-1].date()), "vars": list(sizes)}
    (out_dir / "weather_meta.json").write_text(json.dumps(info), encoding="utf-8")
    return info
