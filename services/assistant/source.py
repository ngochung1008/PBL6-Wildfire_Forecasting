"""Nguồn dự báo cho một ngày mục tiêu T, chỉ đọc file đã có.

Thứ tự: bản tin đã phát hành mới nhất trước T (v5.0 + NWP, data/v4/predictions) → nếu T đã qua: hindcast tính sẵn
(v5.0 lõi, data/v4/lookup, dự báo trước 1 ngày) → không có dữ liệu (nói rõ lý do, KHÔNG trả 0 %).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from services.api.routers import lookup_routes as LR
from vnfire.config import OPS_MAX_LEAD, V4_PRED

SERVED, CORE = "v5.0 + NWP", "v5.0 lõi (không dùng dự báo thời tiết)"


@dataclass(frozen=True)
class Day:
    """Dự báo cho một ngày trên đủ 2.793 ô (theo đúng thứ tự lưới)."""
    target: date
    as_of: date
    lead: int
    kind: str  # forecast | hindcast
    model: str
    p: np.ndarray
    thr: float
    level: np.ndarray
    alert: np.ndarray


def _levels(p: np.ndarray, thr: float) -> np.ndarray:  # cùng công thức vnfire.models.grid005 / ops.daily
    return 1 + (p >= 0.5 * thr).astype(int) + (p >= thr) + (p >= 2 * thr) + (p >= 4 * thr)


@lru_cache(maxsize=8)
def _bulletin(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path, columns=["cell_idx", "lead", "p_fire", "threshold", "alert", "risk_level", "model"])


@lru_cache(maxsize=512)
def _hindcast(target: date, lead: int, kind: str) -> Day | None:
    m = LR._meta()
    i = (target - pd.Timestamp(m["t_start"]).date()).days
    if not 0 <= i < m["n_days"] or lead not in m["leads"]:
        return None
    p = np.asarray(LR._arr(f"p_v50_l{lead}")[i], dtype=np.float32)
    thr = np.float32(m["models"]["v50"]["thresholds"][str(lead)][0])
    return Day(target, target - timedelta(lead), lead, kind, CORE, p, float(thr), _levels(p, thr), p >= thr)


class Source:
    """today = ngày hiện tại (giờ VN). simulate=True: giả lập 'hôm nay' trong quá khứ để sinh dữ liệu huấn luyện, dùng
    hindcast as-of (today − 1) làm 'bản tin', không bao giờ đọc gì phát hành sau today.
    latest: chỉ dùng bản tin phát hành đến ngày này (để test và lần chấm lại không đổi khi có bản tin mới)."""

    def __init__(self, today: date, simulate: bool = False, pred_dir: Path = V4_PRED, latest: date | None = None) -> None:
        self.today, self.simulate, self.dir = today, simulate, pred_dir
        if simulate:
            self.issued = [today - timedelta(1)]
        else:
            self.issued = sorted(date.fromisoformat(p.name) for p in pred_dir.iterdir()
                                 if p.is_dir() and (p / "cells.parquet").is_file()) if pred_dir.is_dir() else []
            self.issued = [d for d in self.issued if d <= min(today, latest or today)]
        if not self.issued:
            raise RuntimeError("Chưa có bản tin dự báo nào")
        self.as_of = self.issued[-1]
        self.max_lead = 3 if simulate else OPS_MAX_LEAD
        self.horizon_end = self.as_of + timedelta(self.max_lead)
        t0 = pd.Timestamp(LR._meta()["t_start"]).date()
        self.history = (t0, min(pd.Timestamp(LR._meta()["t_end"]).date(), today - timedelta(1)))

    def day(self, t: date) -> Day | None:
        prior = [a for a in self.issued if 1 <= (t - a).days <= self.max_lead]
        if self.simulate:
            if prior:
                return _hindcast(t, (t - prior[-1]).days, "forecast")
        elif prior:
            f = self.dir / str(prior[-1]) / "cells.parquet"
            d = _bulletin(str(f), f.stat().st_mtime)
            d = d[d["lead"] == (t - prior[-1]).days].sort_values("cell_idx")
            if len(d) == len(LR._cells()):
                p = d["p_fire"].to_numpy(np.float32)
                core = str(d["model"].iloc[0]) != "fire_nwp"
                return Day(t, prior[-1], (t - prior[-1]).days, "forecast" if t >= self.today else "hindcast",
                           CORE if core else SERVED, p, float(d["threshold"].iloc[0]), d["risk_level"].to_numpy(int),
                           d["alert"].to_numpy(bool))
        return _hindcast(t, 1, "hindcast") if self.history[0] <= t <= self.history[1] else None

    def why_missing(self, t: date) -> str:
        f = "%d/%m/%Y"
        if t > self.horizon_end:
            return f"Ngoài phạm vi dự báo: hệ thống chỉ có dự báo đến hết {self.horizon_end.strftime(f)}."
        if t < self.history[0]:
            return f"Không có dữ liệu trước {self.history[0].strftime(f)}: vệ tinh VIIRS dùng làm nhãn chỉ có từ 20/01/2012."
        return f"Không có bản tin hay dữ liệu tính sẵn cho ngày {t.strftime(f)}."
