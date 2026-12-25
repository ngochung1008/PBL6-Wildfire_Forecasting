"""Vectorised fire-danger indices over (days x cells).

1. Canadian Forest Fire Weather Index System (Van Wagner 1987; latitude-adjusted day-length factors as in the
   R package `cffdrs`). Inputs are the 13:00 local observations and the 24 h rain ending at 13:00, run
   continuously from 2000 so the slow codes (DMC, DC) are properly spun up.
2. Modified Nesterov index P (Vietnam Forest Protection Department method, Phạm Ngọc Hưng 1988;
   cấp dự báo per QĐ 127/2000/QĐ-BNN-KL): P_i = K_i * (P_{i-1} + T13_i * d13_i), with d13 the saturation
   deficit at 13h (hPa) and K = 0 on days with rain >= 5 mm (index restarts).

Both functions accept a ``state`` dict so the daily operational job continues exactly where history ended.
"""

from __future__ import annotations

import numpy as np

# day-length adjustment factors
_ELL_46N = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0])
_ELL_10_30N = np.array([7.9, 8.4, 8.9, 9.5, 9.9, 10.2, 10.1, 9.7, 9.1, 8.6, 8.1, 7.8])
_FL_N = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])

NESTEROV_CLASSES = (1000.0, 2500.0, 5000.0, 10000.0)  # upper bounds of cấp I..IV; > 10000 = cấp V


def day_length_factors(lat: np.ndarray, month: int) -> tuple[np.ndarray, np.ndarray]:
    lat = np.asarray(lat, dtype=np.float64)
    m = month - 1
    ell = np.where(lat > 30, _ELL_46N[m], np.where(lat > 10, _ELL_10_30N[m], 9.0))
    fl = np.where(lat > 20, _FL_N[m], 1.4)
    return ell, fl


def ffmc_step(ffmc0, T, H, W, ro):
    mo = 147.2 * (101.0 - ffmc0) / (59.5 + ffmc0)
    rf = np.maximum(ro - 0.5, 1e-9)
    wet = ro > 0.5
    add = 42.5 * rf * np.exp(-100.0 / (251.0 - mo)) * (1.0 - np.exp(-6.93 / rf))
    add_hi = add + 0.0015 * np.square(np.maximum(mo - 150.0, 0.0)) * np.sqrt(rf)
    mo = np.where(wet, np.where(mo > 150.0, mo + add_hi, mo + add), mo)
    mo = np.minimum(mo, 250.0)
    ed = 0.942 * H**0.679 + 11.0 * np.exp((H - 100.0) / 10.0) + 0.18 * (21.1 - T) * (1.0 - np.exp(-0.115 * H))
    ew = 0.618 * H**0.753 + 10.0 * np.exp((H - 100.0) / 10.0) + 0.18 * (21.1 - T) * (1.0 - np.exp(-0.115 * H))
    ko = 0.424 * (1.0 - (H / 100.0) ** 1.7) + 0.0694 * np.sqrt(W) * (1.0 - (H / 100.0) ** 8)
    kd = ko * 0.581 * np.exp(0.0365 * T)
    k1 = 0.424 * (1.0 - ((100.0 - H) / 100.0) ** 1.7) + 0.0694 * np.sqrt(W) * (1.0 - ((100.0 - H) / 100.0) ** 8)
    kw = k1 * 0.581 * np.exp(0.0365 * T)
    m = np.where(mo > ed, ed + (mo - ed) * 10.0 ** (-kd), np.where(mo < ew, ew - (ew - mo) * 10.0 ** (-kw), mo))
    return np.clip(59.5 * (250.0 - m) / (147.2 + m), 0.0, 101.0)


def dmc_step(dmc0, T, H, ro, ell):
    T = np.maximum(T, -1.1)
    rk = 1.894 * (T + 1.1) * (100.0 - H) * ell * 1e-4
    re = 0.92 * ro - 1.27
    mo = 20.0 + np.exp(5.6348 - dmc0 / 43.43)
    b = np.where(dmc0 <= 33.0, 100.0 / (0.5 + 0.3 * dmc0), np.where(dmc0 <= 65.0, 14.0 - 1.3 * np.log(np.maximum(dmc0, 1e-6)), 6.2 * np.log(np.maximum(dmc0, 1e-6)) - 17.2))
    mr = mo + 1000.0 * re / (48.77 + b * re)
    pr = 244.72 - 43.43 * np.log(np.maximum(mr - 20.0, 1e-6))
    pr = np.where(ro > 1.5, np.maximum(pr, 0.0), dmc0)
    return np.maximum(pr + rk, 0.0)


def dc_step(dc0, T, ro, fl):
    T = np.maximum(T, -2.8)
    pe = np.maximum((0.36 * (T + 2.8) + fl) / 2.0, 0.0)
    rd = 0.83 * ro - 1.27
    qo = 800.0 * np.exp(-dc0 / 400.0)
    qr = qo + 3.937 * np.maximum(rd, 0.0)
    dr = 400.0 * np.log(800.0 / np.maximum(qr, 1e-6))
    dr = np.where(ro > 2.8, np.maximum(dr, 0.0), dc0)
    return dr + pe


def isi_calc(ffmc, W):
    fm = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
    sf = 19.115 * np.exp(-0.1386 * fm) * (1.0 + fm**5.31 / 4.93e7)
    return sf * np.exp(0.05039 * W)


def bui_calc(dmc, dc):
    s = dmc + 0.4 * dc
    lo = np.where(s > 0, 0.8 * dmc * dc / np.maximum(s, 1e-9), 0.0)
    hi = dmc - (1.0 - 0.8 * dc / np.maximum(s, 1e-9)) * (0.92 + (0.0114 * dmc) ** 1.7)
    return np.maximum(np.where(dmc <= 0.4 * dc, lo, hi), 0.0)


def fwi_calc(isi, bui):
    bb = np.where(bui <= 80.0, 0.1 * isi * (0.626 * bui**0.809 + 2.0), 0.1 * isi * (1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui))))
    return np.where(bb <= 1.0, bb, np.exp(2.72 * (0.434 * np.log(np.maximum(bb, 1e-9))) ** 0.647))


def run_fwi(
    T: np.ndarray, H: np.ndarray, W: np.ndarray, R: np.ndarray, months: np.ndarray, lat: np.ndarray, state: dict | None = None
) -> tuple[dict[str, np.ndarray], dict]:
    """Run the FWI system over [days, cells]. Returns arrays and the final state for continuation."""
    n_d, n_c = T.shape
    ffmc = np.full(n_c, 85.0) if state is None else state["ffmc"].astype(np.float64)
    dmc = np.full(n_c, 6.0) if state is None else state["dmc"].astype(np.float64)
    dc = np.full(n_c, 15.0) if state is None else state["dc"].astype(np.float64)
    out = {k: np.zeros((n_d, n_c), dtype=np.float32) for k in ("ffmc", "dmc", "dc", "isi", "bui", "fwi")}
    ell_c = {m: day_length_factors(lat, m) for m in range(1, 13)}
    for d in range(n_d):
        t = T[d].astype(np.float64)
        h = np.clip(H[d].astype(np.float64), 1.0, 100.0)
        w = np.maximum(W[d].astype(np.float64), 0.0)
        r = np.maximum(R[d].astype(np.float64), 0.0)
        ell, fl = ell_c[int(months[d])]
        ffmc = ffmc_step(ffmc, t, h, w, r)
        dmc = dmc_step(dmc, t, h, r, ell)
        dc = dc_step(dc, t, r, fl)
        isi = isi_calc(ffmc, w)
        bui = bui_calc(dmc, dc)
        fwi = fwi_calc(isi, bui)
        out["ffmc"][d], out["dmc"][d], out["dc"][d] = ffmc, dmc, dc
        out["isi"][d], out["bui"][d], out["fwi"][d] = isi, bui, fwi
    return out, {"ffmc": ffmc.astype(np.float32), "dmc": dmc.astype(np.float32), "dc": dc.astype(np.float32)}


def saturation_deficit_hpa(T: np.ndarray, Td: np.ndarray) -> np.ndarray:
    es = 6.1078 * np.exp(17.27 * T / (T + 237.3))
    ea = 6.1078 * np.exp(17.27 * Td / (Td + 237.3))
    return np.maximum(es - ea, 0.0)


def run_nesterov(T13: np.ndarray, d13: np.ndarray, rain: np.ndarray, state: np.ndarray | None = None, rain_reset_mm: float = 5.0):
    """Modified Nesterov P (VN). Returns (P[days, cells], final state)."""
    n_d, n_c = T13.shape
    P = np.zeros(n_c) if state is None else state.astype(np.float64)
    out = np.zeros((n_d, n_c), dtype=np.float32)
    for d in range(n_d):
        k = (rain[d] < rain_reset_mm).astype(np.float64)
        P = k * (P + np.maximum(T13[d], 0.0) * d13[d])
        out[d] = P
    return out, P.astype(np.float32)


def nesterov_class(P: np.ndarray) -> np.ndarray:
    """Cấp dự báo cháy rừng I..V (1..5) from P."""
    return (1 + np.searchsorted(np.asarray(NESTEROV_CLASSES), P, side="left")).astype(np.int8)
