"""services/api/services/forecast/x5s_service.py
------------------------------------------------
Dịch vụ dự báo X5s (lưới 0,1°, 2.793 ô đất liền) cho web.

- Mô hình: gói ``data/05_multimodal_fusion/g010/models_x5s`` (6 LightGBM + 9 CNN + 3 GNN, trộn logistic),
  chạy qua ``ml_pipeline/06_grid010/x5s_infer.py``.
- Dữ liệu: khối đặc trưng ``data/v5/cube/feat_lu`` + ``v4feat_lu`` + ``data/v5/unet`` (gói ``shared2``).
- Chế độ: chạy lại quá khứ (hindcast). Thời tiết 3 ngày tới lấy từ chính khối dữ liệu, tức là dự báo hoàn hảo,
  nên kết quả trên web lạc quan hơn một chút so với khi vận hành bằng dự báo thật.
- Khối dữ liệu kết thúc 2026-12-10, nên ngày phát bản tin muộn nhất là 2026-12-07.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from services.api.core.model_registry import PROJECT_ROOT

logger = logging.getLogger(__name__)

G010_DIR = PROJECT_ROOT / "ml_pipeline" / "06_grid010"
PKG_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "g010" / "models_x5s"
REQUIRED_PATHS = {
    "khối đặc trưng feat_lu": PROJECT_ROOT / "data" / "v5" / "cube" / "feat_lu" / "meta.json",
    "đặc trưng bổ sung v4feat_lu": PROJECT_ROOT / "data" / "v5" / "cube" / "v4feat_lu",
    "đầu vào mạng (data/v5/unet)": PROJECT_ROOT / "data" / "v5" / "unet" / "meta.json",
    "gió u13/v13 (data/v4/cube/extra)": PROJECT_ROOT / "data" / "v4" / "cube" / "extra" / "u13.npy",
    "gói mô hình models_x5s": PKG_DIR / "manifest.json",
}
WINDOWS = ("24h", "48h", "72h")
K = {"24h": 1, "48h": 2, "72h": 3}
MIN_ISSUE_DATE = pd.Timestamp("2012-03-01")
# Bản F5 trong models_x5s: học 2012-03 → 2025-12, học trộn / hiệu chỉnh / ngưỡng trên 2026-01 → 07.
F5_TRAIN_END = pd.Timestamp("2025-12-31")
F5_TUNE_END = pd.Timestamp("2026-07-31")
WEATHER_FIELDS = {
    "fwi": 1, "ffmc": 1, "rh_min": 0, "vpd13": 2, "t_max": 1, "wind_max": 1,
    "rain24": 1, "rain_3d": 1, "dry_days": 0, "days_since_ff": 0,
}
HISTORY_FIELDS = ("t_max", "rh_min", "vpd13", "rain24", "fwi", "ffmc", "wind_max")

# PR-AUC của X5s trên các năm ngoài mẫu (chấm từng ô, nhãn LU), lấy từ reports/GRID010_MODEL_REVIEW_REPORT.md
# và shared2/README.md mục 5.1. Mỗi năm được chấm bằng mô hình chưa thấy năm đó.
EVAL_PR_AUC = [
    {"period": "2023", "fold": "A", "24h": 0.4260, "48h": 0.5248, "72h": 0.5778},
    {"period": "2024", "fold": "B", "24h": 0.4011, "48h": 0.5074, "72h": 0.5695},
    {"period": "2025–26 (Test)", "fold": "T", "24h": 0.3611, "48h": 0.4600, "72h": 0.5176},
    {"period": "Toàn bộ 2023–26", "fold": "A+B+T", "24h": 0.3912, "48h": 0.4921, "72h": 0.5495},
]
VERSION_PR_AUC = [
    {"model": "v3", "desc": "chỉ LightGBM, nhãn L0", "24h": 0.349, "48h": 0.449, "72h": 0.507},
    {"model": "v5", "desc": "2 LightGBM, nhãn LU", "24h": 0.362, "48h": 0.463, "72h": 0.521},
    {"model": "v5U", "desc": "v5 + 1 U-Net", "24h": 0.385, "48h": 0.485, "72h": 0.543},
    {"model": "E9", "desc": "v5 + 9 CNN", "24h": 0.388, "48h": 0.489, "72h": 0.547},
    {"model": "X5s", "desc": "E9 + 3 GNN", "24h": 0.391, "48h": 0.492, "72h": 0.550},
]


class X5sUnavailable(RuntimeError):
    """Thiếu dữ liệu hoặc gói mô hình X5s trên máy chủ."""


def sample_period(ts: pd.Timestamp) -> Dict[str, str]:
    """Ngày phát bản tin nằm ở đâu so với dữ liệu học của bản F5 (để đọc phần đối chứng cho đúng)."""
    if ts + pd.Timedelta(days=3) <= F5_TRAIN_END:
        return {"code": "in_train", "label": "Trong giai đoạn học (2012-03 → 2025-12)",
                "note": "Mô hình đã học các ngày này: phần đối chứng với cháy thật chỉ để minh hoạ, lạc quan hơn thực tế."}
    if ts <= F5_TUNE_END:
        return {"code": "tune", "label": "Giai đoạn tune (2026-01 → 07)",
                "note": "Dùng để học trọng số trộn, hiệu chỉnh và ngưỡng: đối chứng hơi lạc quan."}
    return {"code": "out_of_sample", "label": "Ngoài mẫu (sau 2026-07)",
            "note": "Mô hình chưa thấy các ngày này: đối chứng phản ánh đúng năng lực (trừ việc thời tiết là dự báo hoàn hảo)."}


def province_display(name: str) -> str:
    """'BàRịa-VũngTàu' -> 'Bà Rịa-Vũng Tàu' (tên tỉnh trong lưới 0,1° viết liền)."""
    out: List[str] = []
    for i, ch in enumerate(str(name)):
        if i > 0 and ch.isupper() and str(name)[i - 1].islower():
            out.append(" ")
        out.append(ch)
    return "".join(out)


def _r(v: float, digits: int) -> Optional[float]:
    f = float(v)
    return round(f, digits) if np.isfinite(f) else None


class X5sForecastService:
    """Nạp X5s một lần (lười), chấm theo ngày và lưu đệm LRU các ngày đã chấm."""

    def __init__(self, max_cached_days: int = 24) -> None:
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._max_cached_days = max_cached_days
        self._model: Any = None
        self._load_error: Optional[str] = None
        self._load_seconds: Optional[float] = None
        self._static: Optional[Dict[str, Any]] = None
        self._meta: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ trạng thái và nạp mô hình
    def missing_inputs(self) -> List[str]:
        return [name for name, path in REQUIRED_PATHS.items() if not path.exists()]

    def status(self) -> Dict[str, Any]:
        missing = self.missing_inputs()
        return {
            "available": not missing and self._load_error is None,
            "loaded": self._model is not None,
            "missing_inputs": missing,
            "load_error": self._load_error,
            "load_seconds": self._load_seconds,
            "package_dir": str(PKG_DIR.relative_to(PROJECT_ROOT)),
        }

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            missing = self.missing_inputs()
            if missing:
                raise X5sUnavailable(
                    "Chưa có dữ liệu / mô hình X5s trên máy chủ: thiếu " + ", ".join(missing)
                    + ". Chép gói shared2 vào repo theo README (mục 1.4)."
                )
            t0 = time.perf_counter()
            try:
                if str(G010_DIR) not in sys.path:
                    sys.path.insert(0, str(G010_DIR))
                import x5s_infer  # noqa: PLC0415  (nạp lười: torch + lightgbm + khối dữ liệu)

                model = x5s_infer.X5S()
            except Exception as exc:  # pragma: no cover - lỗi môi trường
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Không nạp được X5s")
                raise X5sUnavailable(f"Không nạp được mô hình X5s: {self._load_error}") from exc
            self._load_seconds = round(time.perf_counter() - t0, 1)
            self._model = model
            self._static = self._build_static(model)
            logger.info("Đã nạp X5s trong %.1f s", self._load_seconds)
            return model

    def warm_up(self) -> None:
        """Nạp mô hình ở luồng nền khi máy chủ khởi động (bỏ qua nếu thiếu dữ liệu)."""
        if self.missing_inputs():
            logger.warning("X5s: thiếu dữ liệu %s, bỏ qua bước nạp sẵn", self.missing_inputs())
            return
        try:
            self._get_model()
        except X5sUnavailable as exc:
            logger.warning("X5s: %s", exc)

    @staticmethod
    def _build_static(model: Any) -> Dict[str, Any]:
        from vnfire.regions import REGIONS  # noqa: PLC0415

        g = model.S.grid
        lut = {p: r for r, ps in REGIONS.items() for p in ps}
        prov_raw = g["province_name"].astype(str).to_numpy()
        return {
            "grid_id": g["grid_id"].astype(str).to_numpy(),
            "lat": g["lat_center"].to_numpy(np.float64),
            "lon": g["lon_center"].to_numpy(np.float64),
            "province": np.array([province_display(p) for p in prov_raw]),
            "region": np.array([lut.get(p, "Khác") for p in prov_raw]),
            "forest_ratio": g["forest_ratio"].to_numpy(np.float64),
            "index": {gid: i for i, gid in enumerate(g["grid_id"].astype(str))},
        }

    # ------------------------------------------------------------------ khoảng ngày
    def _date_bounds(self, model: Any) -> tuple[pd.Timestamp, pd.Timestamp]:
        dates = model.S.dates
        return max(MIN_ISSUE_DATE, dates[0]), dates[len(dates) - 4]  # cần thời tiết t0+1..t0+3 trong khối

    def _resolve_date(self, model: Any, requested: Optional[str]) -> pd.Timestamp:
        lo, hi = self._date_bounds(model)
        if not requested:
            return hi
        try:
            ts = pd.Timestamp(str(requested).strip()).normalize()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Ngày không hợp lệ: '{requested}' (cần YYYY-MM-DD).") from exc
        if ts < lo or ts > hi:
            raise ValueError(
                f"X5s chỉ chấm được ngày phát bản tin từ {lo.date()} đến {hi.date()} "
                f"(khối dữ liệu kết thúc {model.S.dates[-1].date()})."
            )
        return ts

    def meta(self) -> Dict[str, Any]:
        model = self._get_model()
        if self._meta is not None:
            return self._meta
        S = model.S
        lo, hi = self._date_bounds(model)
        # ngày mẫu: ngày có nhiều ô cháy nhất ở t0+1 (cách nhau ≥ 10 ngày), ngoài mẫu (sau 2026-07) và 2023–2025
        def top_days(a: pd.Timestamp, b: pd.Timestamp, n_pick: int) -> List[Dict[str, Any]]:
            t_lo, t_hi = S.date_index(a), S.date_index(b)
            nxt = np.asarray(S.y_fire[t_lo + 1: t_hi + 2] > 0).sum(1).astype(int)
            nxt = np.where(np.asarray(S.label_valid[t_lo + 1: t_hi + 2], bool), nxt, -1)
            got: List[Dict[str, Any]] = []
            for off in np.argsort(-nxt, kind="stable"):
                t0 = t_lo + int(off)
                if nxt[off] > 0 and all(abs(t0 - g["_t0"]) >= 10 for g in got):
                    ts0 = S.dates[t0]
                    got.append({"_t0": t0, "date": str(ts0.date()), "fire_cells_next_day": int(nxt[off]),
                                "period": sample_period(ts0)["code"]})
                if len(got) >= n_pick:
                    break
            return got

        samples = top_days(F5_TUNE_END + pd.Timedelta(days=1), hi, 3) + top_days(pd.Timestamp("2023-01-01"), F5_TRAIN_END - pd.Timedelta(days=3), 4)
        samples.sort(key=lambda s: s["date"])
        man = model.man
        self._meta = {
            "model": "X5s",
            "model_version": man.get("version", "X5s"),
            "label": man.get("label", "LU"),
            "grid": {"resolution_deg": 0.1, "n_cells": int(S.n_cells)},
            "date_min": str(lo.date()),
            "date_max": str(hi.date()),
            "data_end": str(S.dates[-1].date()),
            "default_date": str(hi.date()),
            "forecast_source": "Chạy lại quá khứ: thời tiết 3 ngày tới lấy từ dữ liệu ERA5-Land thật (dự báo hoàn hảo)",
            "f5_periods": {"train": "2012-03-01 → 2025-12-31", "tune": "2026-01-01 → 2026-07-31",
                           "out_of_sample": f"2026-08-01 → {hi.date()} (nhãn thiếu 2026-07-30 → 09-23)"},
            "sample_dates": [{k: v for k, v in s.items() if k != "_t0"} for s in samples],
            "components": [
                {"family": "LightGBM", "count": 6, "size": "2.994 cây", "role": "Đặc trưng bảng tại từng ô"},
                {"family": "CNN (unet, unet:tol, m1s)", "count": 9, "size": "18,6 triệu tham số", "role": "Bối cảnh không gian trên cả bản đồ"},
                {"family": "GNN (GINE + gió 13h)", "count": 3, "size": "0,79 triệu tham số", "role": "Lan truyền giữa các ô theo gió và địa hình"},
            ],
            "windows": {
                h: {
                    "blend": man["windows"][h]["blend"],
                    "threshold_fp_v5_raw_blend": man["windows"][h]["threshold_fp_v5_raw_blend"],
                    "threshold_f1_calibrated": man["windows"][h]["threshold_f1_calibrated"],
                    "tune_pr_auc": man["windows"][h].get("tune_pr_auc_lu", {}),
                }
                for h in WINDOWS
            },
            "tier_b": man.get("tier_b", {"zones_per_day": 40, "nms_radius_cells": 1}),
            "eval_pr_auc": EVAL_PR_AUC,
            "version_pr_auc": VERSION_PR_AUC,
            "status": self.status(),
        }
        return self._meta

    # ------------------------------------------------------------------ dự báo theo ngày
    def daily(self, requested_date: Optional[str] = None, op: str = "fp_v5") -> Dict[str, Any]:
        if op not in {"fp_v5", "f1"}:
            raise ValueError("op phải là 'fp_v5' hoặc 'f1'.")
        model = self._get_model()
        ts = self._resolve_date(model, requested_date)
        key = f"{ts.date()}::{op}"
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        with self._predict_lock:
            t_start = time.perf_counter()
            df, info = model.predict(ts, None, op)
            elapsed = round(time.perf_counter() - t_start, 2)
        out = self._assemble(model, ts, df, info, op, elapsed)
        with self._cache_lock:
            self._cache[key] = out
            while len(self._cache) > self._max_cached_days:
                self._cache.popitem(last=False)
        return out

    def _observed(self, model: Any, t0: int, k: int) -> Optional[np.ndarray]:
        """Ô có cháy thật (nhãn LU) trong t0+1..t0+k; None nếu thiếu nhãn ở một ngày nào đó."""
        S = model.S
        if t0 + k >= len(S.dates) or not bool(np.all(S.label_valid[t0 + 1: t0 + k + 1])):
            return None
        return np.asarray(S.y_fire[t0 + 1: t0 + k + 1] > 0).any(0)

    def _assemble(self, model: Any, ts: pd.Timestamp, df: pd.DataFrame, info: Dict[str, Any], op: str,
                  elapsed: float) -> Dict[str, Any]:
        S, st = model.S, self._static
        assert st is not None
        t0 = S.date_index(ts)
        n = S.n_cells
        per: Dict[str, Dict[str, np.ndarray]] = {}
        for h in WINDOWS:
            x = df[df["window"] == h].sort_values("cell_idx")
            per[h] = {
                "p": x["p_cal"].to_numpy(np.float64),
                "raw": x["p_x5s"].to_numpy(np.float64),
                "lgb": x["p_lgb"].to_numpy(np.float64),
                "cnn": x["p_unet"].to_numpy(np.float64),
                "gnn": x["p_gnn"].to_numpy(np.float64),
                "alert": x["alert_A"].to_numpy().astype(bool),
                "zone": x["in_zone_B"].to_numpy().astype(bool),
                "zc": x["zone_center_B"].to_numpy().astype(bool),
                "target_start": str(x["target_start"].iloc[0]),
                "target_end": str(x["target_end"].iloc[0]),
            }
        clean = df[df["window"] == "24h"].sort_values("cell_idx")["clean"].to_numpy().astype(bool)
        observed = {h: self._observed(model, t0, K[h]) for h in WINDOWS}
        weather = {f: np.asarray(model.day_array(f, t0), np.float64) for f in WEATHER_FIELDS}
        rank24 = np.empty(n, int)
        rank24[np.argsort(-per["24h"]["p"], kind="stable")] = np.arange(1, n + 1)

        windows_out: Dict[str, Any] = {}
        for h in WINDOWS:
            w = per[h]
            warned = w["alert"] | w["zone"]
            item: Dict[str, Any] = {
                "target_start": w["target_start"],
                "target_end": w["target_end"],
                "threshold": float(
                    model.man["windows"][h]["threshold_f1_calibrated" if op == "f1" else "threshold_fp_v5_raw_blend"]
                ),
                "threshold_on": "p_cal" if op == "f1" else "p_raw",
                "alerts_A": int(w["alert"].sum()),
                "zones_B": int(w["zc"].sum()),
                "cells_in_zones_B": int(w["zone"].sum()),
                "warned_cells": int(warned.sum()),
                "mean_p": round(float(w["p"].mean()), 5),
                "max_p": round(float(w["p"].max()), 5),
                "observed_available": observed[h] is not None,
            }
            obs = observed[h]
            if obs is not None:
                new = obs & clean
                item.update({
                    "observed_fire_cells": int(obs.sum()),
                    "observed_new_fire_cells": int(new.sum()),
                    "hits_A": int((obs & w["alert"]).sum()),
                    "hits_warned": int((obs & warned).sum()),
                    "hits_new_in_zones_B": int((new & w["zone"]).sum()),
                    "precision_A": round(float((obs & w["alert"]).sum() / max(int(w["alert"].sum()), 1)), 4),
                    "recall_A": round(float((obs & w["alert"]).sum() / max(int(obs.sum()), 1)), 4),
                })
            windows_out[h] = item

        cells: List[Dict[str, Any]] = []
        for i in range(n):
            cells.append({
                "grid_id": str(st["grid_id"][i]),
                "lat": float(st["lat"][i]),
                "lon": float(st["lon"][i]),
                "province": str(st["province"][i]),
                "region": str(st["region"][i]),
                "forest_ratio": round(float(st["forest_ratio"][i]), 4),
                "p": {h: round(float(per[h]["p"][i]), 5) for h in WINDOWS},
                "p_lgb": {h: round(float(per[h]["lgb"][i]), 5) for h in WINDOWS},
                "p_cnn": {h: round(float(per[h]["cnn"][i]), 5) for h in WINDOWS},
                "p_gnn": {h: round(float(per[h]["gnn"][i]), 5) for h in WINDOWS},
                "alert_A": {h: bool(per[h]["alert"][i]) for h in WINDOWS},
                "zone_B": {h: bool(per[h]["zone"][i]) for h in WINDOWS},
                "zone_center_B": {h: bool(per[h]["zc"][i]) for h in WINDOWS},
                "observed": {h: (None if observed[h] is None else bool(observed[h][i])) for h in WINDOWS},
                "recent_fire": bool(not clean[i]),
                "rank_24h": int(rank24[i]),
                "weather": {f: _r(weather[f][i], d) for f, d in WEATHER_FIELDS.items()},
            })

        return {
            "model": "X5s",
            "model_version": model.man.get("version", "X5s"),
            "issue_date": str(ts.date()),
            "period": sample_period(ts),
            "operating_point": op,
            "forecast_source": info.get("forecast_source", ""),
            "inference_seconds": elapsed,
            "n_cells": n,
            "windows": windows_out,
            "cells": cells,
        }

    # ------------------------------------------------------------------ chi tiết 1 ô
    def cell_history(self, grid_id: str, requested_date: Optional[str] = None, days: int = 14) -> Dict[str, Any]:
        model = self._get_model()
        st = self._static
        assert st is not None
        if grid_id not in st["index"]:
            raise KeyError(f"Không có ô '{grid_id}' trong lưới 0,1° (2.793 ô).")
        ts = self._resolve_date(model, requested_date)
        S, c = model.S, st["index"][grid_id]
        t0 = S.date_index(ts)
        a, b = max(t0 - days + 1, 0), min(t0 + 3, len(S.dates) - 1)
        series: List[Dict[str, Any]] = []
        for t in range(a, b + 1):
            row: Dict[str, Any] = {"date": str(S.dates[t].date()), "is_target": t > t0}
            for f in HISTORY_FIELDS:
                row[f] = _r(np.asarray(S.F[f][t, c], np.float64), 2) if f in S.F else None
            row["fire"] = bool(S.y_fire[t, c] > 0) if bool(S.label_valid[t]) else None
            series.append(row)
        y30 = np.asarray(S.y_fire[max(t0 - 29, 0): t0 + 1, c] > 0)
        return {
            "grid_id": grid_id,
            "issue_date": str(ts.date()),
            "province": str(st["province"][c]),
            "region": str(st["region"][c]),
            "fire_days_30d": int(y30.sum()),
            "series": series,
        }


_SERVICE_LOCK = threading.Lock()
_SERVICE: Optional[X5sForecastService] = None


def get_x5s_service() -> X5sForecastService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = X5sForecastService()
        return _SERVICE
