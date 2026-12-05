"""Hệ thống Canadian Fire Weather Index (Van Wagner 1987), tính vector hóa theo từng ô.

Chỉ số phụ thuộc ngày trước đó, nên phải chạy tuần tự theo thời gian với trạng thái FFMC, DMC, DC.
Đầu vào là giá trị khoảng giữa trưa: nhiệt độ °C, độ ẩm %, gió km/h, mưa 24 giờ mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Hệ số độ dài ngày theo tháng cho vĩ độ thấp (Lawson & Armitage 2008, dải 10-30 độ Bắc)
DMC_DAY_LENGTH = np.array([7.9, 8.4, 8.9, 9.5, 9.9, 10.2, 10.1, 9.7, 9.1, 8.6, 8.1, 7.8])
DC_DAY_LENGTH = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])


@dataclass
class FWIState:
    ffmc: np.ndarray
    dmc: np.ndarray
    dc: np.ndarray

    @classmethod
    def initial(cls, n_cells: int) -> "FWIState":
        return cls(np.full(n_cells, 85.0), np.full(n_cells, 6.0), np.full(n_cells, 15.0))


def _ffmc(prev: np.ndarray, temp: np.ndarray, rh: np.ndarray, wind: np.ndarray, rain: np.ndarray) -> np.ndarray:
    mo = 147.2 * (101.0 - prev) / (59.5 + prev)
    wet = rain > 0.5
    rf = np.where(wet, rain - 0.5, 0.0)
    safe_rf = np.maximum(rf, 1e-9)
    gain = 42.5 * safe_rf * np.exp(-100.0 / (251.0 - mo)) * (1.0 - np.exp(-6.93 / safe_rf))
    extra = 0.0015 * (mo - 150.0) ** 2 * np.sqrt(safe_rf)
    mo = np.where(wet, np.minimum(np.where(mo > 150.0, mo + gain + extra, mo + gain), 250.0), mo)

    ed = 0.942 * rh**0.679 + 11.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - np.exp(-0.115 * rh))
    ew = 0.618 * rh**0.753 + 10.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - np.exp(-0.115 * rh))
    k0d = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * np.sqrt(wind) * (1.0 - (rh / 100.0) ** 8)
    kd = k0d * 0.581 * np.exp(0.0365 * temp)
    k0w = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * np.sqrt(wind) * (1.0 - ((100.0 - rh) / 100.0) ** 8)
    kw = k0w * 0.581 * np.exp(0.0365 * temp)
    m = np.where(mo > ed, ed + (mo - ed) * 10.0 ** (-kd), np.where(mo < ew, ew - (ew - mo) * 10.0 ** (-kw), mo))
    return np.clip(59.5 * (250.0 - m) / (147.2 + m), 0.0, 101.0)


def _dmc(prev: np.ndarray, temp: np.ndarray, rh: np.ndarray, rain: np.ndarray, month: int) -> np.ndarray:
    value = prev.copy()
    wet = rain > 1.5
    re = 0.92 * rain - 1.27
    mo = 20.0 + np.exp(5.6348 - value / 43.43)
    b = np.where(
        value <= 33.0,
        100.0 / (0.5 + 0.3 * value),
        np.where(
            value <= 65.0,
            14.0 - 1.3 * np.log(np.maximum(value, 1e-6)),
            6.2 * np.log(np.maximum(value, 1e-6)) - 17.2,
        ),
    )
    safe_re = np.maximum(re, 1e-9)
    mr = mo + 1000.0 * safe_re / (48.77 + b * safe_re)
    value = np.where(wet, np.maximum(244.72 - 43.43 * np.log(np.maximum(mr - 20.0, 1e-6)), 0.0), value)
    k = 1.894 * (np.maximum(temp, -1.1) + 1.1) * (100.0 - rh) * DMC_DAY_LENGTH[month - 1] * 1e-6
    return value + 100.0 * k


def _dc(prev: np.ndarray, temp: np.ndarray, rain: np.ndarray, month: int) -> np.ndarray:
    value = prev.copy()
    wet = rain > 2.8
    rd = 0.83 * rain - 1.27
    qo = 800.0 * np.exp(-value / 400.0)
    qr = qo + 3.937 * np.maximum(rd, 0.0)
    value = np.where(wet, np.maximum(400.0 * np.log(800.0 / np.maximum(qr, 1e-6)), 0.0), value)
    v = np.maximum(0.36 * (np.maximum(temp, -2.8) + 2.8) + DC_DAY_LENGTH[month - 1], 0.0)
    return value + 0.5 * v


def _isi(ffmc: np.ndarray, wind: np.ndarray) -> np.ndarray:
    m = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
    ff = 91.9 * np.exp(-0.1386 * m) * (1.0 + m**5.31 / 4.93e7)
    return 0.208 * np.exp(0.05039 * wind) * ff


def _bui(dmc: np.ndarray, dc: np.ndarray) -> np.ndarray:
    denominator = np.maximum(dmc + 0.4 * dc, 1e-6)
    low = 0.8 * dmc * dc / denominator
    high = dmc - (1.0 - 0.8 * dc / denominator) * (0.92 + (0.0114 * dmc) ** 1.7)
    return np.maximum(np.where(dmc <= 0.4 * dc, low, high), 0.0)


def _fwi(isi: np.ndarray, bui: np.ndarray) -> np.ndarray:
    fd = np.where(bui <= 80.0, 0.626 * bui**0.809 + 2.0, 1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui)))
    b = 0.1 * isi * fd
    return np.where(b > 1.0, np.exp(2.72 * (0.434 * np.log(np.maximum(b, 1.0))) ** 0.647), b)


def step(
    state: FWIState,
    temp: np.ndarray,
    rh: np.ndarray,
    wind_kmh: np.ndarray,
    rain: np.ndarray,
    month: int,
) -> tuple[FWIState, dict[str, np.ndarray]]:
    rh = np.clip(rh, 0.0, 100.0)
    rain = np.maximum(rain, 0.0)
    ffmc = _ffmc(state.ffmc, temp, rh, wind_kmh, rain)
    dmc = _dmc(state.dmc, temp, rh, rain, month)
    dc = _dc(state.dc, temp, rain, month)
    isi = _isi(ffmc, wind_kmh)
    bui = _bui(dmc, dc)
    fwi = _fwi(isi, bui)
    return FWIState(ffmc, dmc, dc), {"ffmc": ffmc, "dmc": dmc, "dc": dc, "isi": isi, "bui": bui, "fwi": fwi}
