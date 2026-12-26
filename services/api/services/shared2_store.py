"""Dữ liệu cho bộ chuyển đổi mô hình: kho 79 ngày đã kiểm chứng (chỉ đọc) và đầu nối bản tin hằng ngày của shared2.

Kho 79 ngày: reports/shared2/ do scripts/shared2_build_web_pack.py dựng.

Đầu nối bản tin hằng ngày (chưa có nguồn): đọc file ở biến môi trường VNFIRE_SHARED2_DAILY, mặc định
data/v4/shared2/shared2_daily_latest.json hoặc .npz. Xác suất phải là xác suất ĐÃ hiệu chuẩn của shared2, thứ tự ô
theo vnfire.grid.load_grid() (xếp theo grid_id).

    JSON: {"schema": "shared2_daily.v1", "as_of": "YYYY-MM-DD", "issued_at_vn": "...", "grid_sha256": "...",
           "models": {"v5U": {"24h": [2793 số], "48h": [...], "72h": [...]}, "X5s": {...}}}
    npz : as_of, grid_sha256 (chuỗi) và các mảng p_<mô hình>_<khung>, ví dụ p_v5U_24h

as_of = ngày cuối có dữ liệu, dự báo bắt đầu từ as_of + 1 (cùng quy ước với bản tin v5.0). File thiếu, cũ hoặc hỏng thì
trả trạng thái tương ứng, KHÔNG trả xác suất, để giao diện quay về v5.0 + NWP.
"""

from __future__ import annotations

import json
import os
import zipfile
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from vnfire.config import REPORTS_V4, V4_DIR, today_vn

PACK_DIR = REPORTS_V4.parent / "shared2"
WINDOWS = {"24h": 1, "48h": 2, "72h": 3}
SHARED2_MODELS = ("v5U", "X5s")
LABELS = ("L0", "LU")
BUDGET_K = 143
MAX_AGE_DAYS = 1  # bản tin tối hôm qua (as_of = hôm qua) vẫn còn hiệu lực cho hôm nay
MISSING_SCRIPTS = ["12_", "13_", "14_", "18_", "28_g010_v5u_daily.py"]
STALE_REASON = "Thiếu quy trình dựng đặc trưng hằng ngày của shared2 (các script 12_, 13_, 14_, 18_, 28_), nên chưa có dự báo mới."

MODEL_INFO: dict[str, dict[str, Any]] = {
    "v5U": {"option": 1, "name": "shared2 · v5U", "detail": "7 mô hình con: 6 LightGBM (2 cho mỗi khung 24/48/72 giờ) và 1 U-Net dùng chung cả 3 khung", "label": "LU",
            "probability": "cumulative", "probability_vi": "cộng dồn 24/48/72 giờ", "fold": "F5"},
    "X5s": {"option": 1, "name": "shared2 · X5s", "detail": "18 mô hình con: 6 LightGBM (2 cho mỗi khung 24/48/72 giờ), 9 CNN và 3 GNN dùng chung cả 3 khung", "label": "LU",
            "probability": "cumulative", "probability_vi": "cộng dồn 24/48/72 giờ", "fold": "F5"},
    "v50": {"option": 2, "name": "v5.0 + NWP", "detail": "LightGBM, có dự báo thời tiết", "label": "L0",
            "probability": "daily", "probability_vi": "ngày đơn 1–7 ngày", "fold": None},
}


class PackError(RuntimeError):
    """Thiếu hoặc hỏng gói dữ liệu 79 ngày."""


# ───────────────────────────── kho 79 ngày ─────────────────────────────
@lru_cache(maxsize=2)
def _summary(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summary() -> dict:
    p = PACK_DIR / "summary.json"
    if not p.is_file():
        raise PackError("Chưa có reports/shared2/summary.json (chạy scripts/shared2_build_web_pack.py)")
    return _summary(str(p), p.stat().st_mtime)


@lru_cache(maxsize=1)
def _pack(path: str, mtime: float) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    n = summary()["n_cells"]
    for lab in LABELS:
        d[f"y_{lab}"] = np.unpackbits(d[f"y_{lab}"], axis=1, count=n).astype(bool)
    d["dates"] = d["dates"].astype(str)
    return d


def pack() -> dict[str, np.ndarray]:
    p = PACK_DIR / "predictions_79d.npz"
    if not p.is_file():
        raise PackError("Chưa có reports/shared2/predictions_79d.npz (chạy scripts/shared2_build_web_pack.py)")
    return _pack(str(p), p.stat().st_mtime)


def _levels(p: np.ndarray, alert: np.ndarray, thr: float) -> np.ndarray:
    """Mức 1..5 cùng quy tắc bản tin v5.0 (vnfire/ops/daily.py): các mốc 1/2, 1, 2, 4 lần ngưỡng của CHÍNH mô hình đó."""
    return np.where(alert, 3 + (p >= 2 * thr).astype(int) + (p >= 4 * thr), 1 + (p >= 0.5 * thr).astype(int))


def level_cuts(thr: float) -> dict[str, float | None]:
    """Xác suất bắt đầu của từng mức; mốc vượt 100 % thì không có mức đó."""
    return {str(k): (round(m * thr, 6) if m * thr <= 1 else None) for k, m in ((2, 0.5), (3, 1), (4, 2), (5, 4))}


def _surface(p: np.ndarray, order: np.ndarray, n_alert: int, thr: float) -> dict[str, Any]:
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    alert = rank <= n_alert
    # ép đúng phía của ngưỡng: p đã làm tròn 4 chữ số không được làm đổi mức cảnh báo
    return {"threshold": round(thr, 6), "level_cuts": level_cuts(thr), "alerts": int(n_alert),
            "p": [round(float(x), 4) for x in p], "rank": rank.tolist(), "level": _levels(p, alert, thr).tolist()}


def archive_day(model: str, day: str, window: str) -> dict[str, Any]:
    """Một ngày trong kho 79 ngày. Ném KeyError kèm câu giải thích nếu ngày không có."""
    d, s, k = pack(), summary(), WINDOWS[window]
    dates = d["dates"].tolist()
    last = dates[len(dates) - k]
    if day not in dates[: len(dates) - k + 1]:
        first_vi, last_vi = (f"{x[8:]}/{x[5:7]}/{x[:4]}" for x in (dates[0], last))
        raise KeyError(f"Không có dữ liệu khung {window} bắt đầu ngày {day}. Kho đối chiếu chỉ gồm {first_vi} đến {last_vi} cho khung này.")
    i = dates.index(day)
    truth = {lab: d[f"y_{lab}"][i : i + k].any(axis=0) for lab in LABELS}

    def score(m: str) -> dict[str, Any]:
        order, n = d[f"order_{m}_{window}"][i], int(d[f"n_alert_{m}_{window}"][i])
        out: dict[str, Any] = {"alerts": n}
        for lab, y in truth.items():
            hit, hit_k, pos = int(y[order[:n]].sum()), int(y[order[:BUDGET_K]].sum()), int(y.sum())
            out[lab] = {"hits": hit, "precision": hit / n if n else None, "recall": hit / pos if pos else None,
                        "hits_k": hit_k, "recall_k": hit_k / pos if pos else None}
        return out

    order = d[f"order_{model}_{window}"][i].astype(np.int64)
    p = np.empty(len(order))
    p[order] = d[f"p_sorted_{model}_{window}"][i] / s["p_scale"]
    targets = dates[i : i + k]
    lost = [t for t in targets if t >= s["period"]["snpp_lost_from"]]
    return {
        "source": "archive", "model": model, "window": window, "date": day, "as_of": str(date.fromisoformat(day) - timedelta(days=1)),
        "target_dates": targets, "label": MODEL_INFO[model]["label"], "converted": model == "v50" and k > 1,
        **_surface(p, order, int(d[f"n_alert_{model}_{window}"][i]), s["thresholds"][model][window]),
        "truth": {lab: np.flatnonzero(y).tolist() for lab, y in truth.items()},
        "snpp_lost_days": lost, "budget_k": BUDGET_K, "scores": {m: score(m) for m in ("v5U", "X5s", "v50")},
    }


# ───────────────────────────── bản tin hằng ngày của shared2 ─────────────────────────────
def daily_path() -> Path | None:
    env = os.environ.get("VNFIRE_SHARED2_DAILY", "").strip()
    cand = [Path(env)] if env else [V4_DIR / "shared2" / f"shared2_daily_latest.{e}" for e in ("json", "npz")]
    return next((p for p in cand if p.is_file()), None)


@lru_cache(maxsize=2)
def _daily(path: str, mtime: float) -> dict[str, Any]:
    """Đọc và kiểm tra file bản tin; ném ValueError nếu không dùng được."""
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            meta = {k: str(z[k]) for k in ("as_of", "grid_sha256", "issued_at_vn") if k in z.files}
            arr = {m: {w: z[f"p_{m}_{w}"] for w in WINDOWS if f"p_{m}_{w}" in z.files} for m in SHARED2_MODELS}
    else:
        j = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(j, dict) or j.get("schema") != "shared2_daily.v1":
            raise ValueError("schema phải là shared2_daily.v1")
        meta = {k: j[k] for k in ("as_of", "grid_sha256", "issued_at_vn") if j.get(k)}
        arr = {m: {w: a for w, a in (j.get("models", {}).get(m) or {}).items() if w in WINDOWS} for m in SHARED2_MODELS}
    try:
        as_of = date.fromisoformat(str(meta["as_of"]))
    except (KeyError, ValueError):
        raise ValueError("thiếu hoặc sai as_of (YYYY-MM-DD)") from None
    s = summary()
    if meta.get("grid_sha256") != s["grid_sha256"]:
        raise ValueError("grid_sha256 không khớp lưới 2.793 ô")
    probs: dict[str, dict[str, np.ndarray]] = {}
    for m, ws in arr.items():
        if not ws:
            continue
        if set(ws) != set(WINDOWS):
            raise ValueError(f"{m} phải có đủ ba khung 24h, 48h, 72h")
        for w, a in ws.items():
            v = np.asarray(a, dtype=np.float64)
            if v.shape != (s["n_cells"],) or not np.isfinite(v).all() or v.min() < 0 or v.max() > 1:
                raise ValueError(f"{m} {w} phải là {s['n_cells']} xác suất trong khoảng 0 đến 1")
            probs.setdefault(m, {})[w] = v
    if not probs:
        raise ValueError("không có mô hình nào trong file")
    return {"as_of": as_of, "issued_at_vn": meta.get("issued_at_vn"), "p": probs}


def live_status(model: str, today: date | None = None) -> dict[str, Any]:
    """ready | stale_data | invalid_file. Chỉ `ready` mới được dùng làm dự báo hôm nay."""
    today = today or today_vn()
    archive_last = summary()["period"]["to"]
    base = {"model": model, "last_date": archive_last, "as_of": None, "issued_at_vn": None, "missing": MISSING_SCRIPTS}
    path = daily_path()
    if path is None:
        return {**base, "status": "stale_data", "reason": STALE_REASON}
    try:
        b = _daily(str(path), path.stat().st_mtime)
    except (ValueError, TypeError, AttributeError, KeyError, OSError, EOFError, zipfile.BadZipFile) as exc:
        return {**base, "status": "invalid_file", "reason": f"Có file bản tin shared2 nhưng không dùng được: {exc}."}
    as_of: date = b["as_of"]
    if as_of > today:
        return {**base, "status": "invalid_file", "reason": f"Bản tin shared2 ghi ngày {as_of} nằm trong tương lai, nên không dùng."}
    if as_of < date.fromisoformat(archive_last) or (today - as_of).days > MAX_AGE_DAYS:
        last = max(archive_last, str(as_of))
        return {**base, "last_date": last, "as_of": str(as_of), "status": "stale_data",
                "reason": f"Bản tin shared2 mới nhất chỉ có dữ liệu đến {as_of:%d/%m/%Y}, đã quá cũ cho hôm nay."}
    if model not in b["p"]:
        return {**base, "status": "stale_data", "reason": f"Bản tin shared2 ngày {as_of:%d/%m/%Y} không có mô hình {model}."}
    return {**base, "status": "ready", "reason": None, "missing": [], "as_of": str(as_of), "issued_at_vn": b["issued_at_vn"],
            "last_date": str(as_of + timedelta(days=max(WINDOWS.values())))}


def live_day(model: str, window: str, today: date | None = None) -> dict[str, Any]:
    """Trạng thái; kèm mặt dự báo CHỈ khi status = ready."""
    st = live_status(model, today)
    if st["status"] != "ready":
        return {**st, "window": window, "forecast": None}
    path = daily_path()
    assert path is not None
    p = _daily(str(path), path.stat().st_mtime)["p"][model][window]
    thr, k = summary()["thresholds"][model][window], WINDOWS[window]
    first = date.fromisoformat(st["as_of"]) + timedelta(days=1)
    return {**st, "window": window, "forecast": {
        "source": "live", "model": model, "window": window, "date": str(first), "as_of": st["as_of"],
        "target_dates": [str(first + timedelta(days=j)) for j in range(k)], "label": MODEL_INFO[model]["label"], "converted": False,
        **_surface(p, np.argsort(-p, kind="stable"), int((p >= thr).sum()), thr),
        "truth": None, "snpp_lost_days": [], "budget_k": BUDGET_K, "scores": None}}
