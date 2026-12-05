"""src/core/physics/weather_utils.py
-----------------------------------
Tiện ích tính toán khí tượng: Vapor Pressure Deficit (Tetens) & tổng trượt nhân quả chịu khuyết dữ liệu.
"""

from __future__ import annotations

import numpy as np

MIN_COVERAGE = 0.8


def vpd_kpa(temp_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Áp suất hơi nước thiếu hụt (kPa) theo công thức Tetens."""
    return 0.61078 * np.exp(17.27 * temp_c / (temp_c + 237.3)) * (1.0 - np.clip(rh, 0, 100) / 100.0)


def rolling_past(history: list[np.ndarray], window: int, n_cells: int | None = None) -> np.ndarray:
    """Tổng của `window` ngày trước, yêu cầu độ phủ tối thiểu 80% số ngày."""
    if len(history) < window:
        size = n_cells if n_cells is not None else history[0].shape[0]
        return np.full(size, np.nan, dtype=np.float32)
    recent = np.stack(history[-window:])
    present = np.isfinite(recent).sum(axis=0)
    with np.errstate(invalid="ignore"):
        total = np.nanmean(np.where(np.isfinite(recent), recent, np.nan), axis=0) * window
    return np.where(present >= MIN_COVERAGE * window, total, np.nan).astype(np.float32)
