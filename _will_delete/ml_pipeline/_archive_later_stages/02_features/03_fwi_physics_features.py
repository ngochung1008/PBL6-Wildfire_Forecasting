"""ml_pipeline/02_features/03_fwi_physics_features.py
------------------------------------------------------
Chuyên đề 3: Hệ thống 6 Chỉ số Vật lý Cháy rừng Canada FWI liên tục 27 năm (2000–2026).

Ý nghĩa vật lý chuẩn Van Wagner (1987):
1. `FFMC`: Độ ẩm lớp lá rụng/cỏ khô bề mặt (1-2cm).
2. `DMC`: Độ ẩm lớp mùn hữu cơ (5-10cm).
3. `DC`: Độ ẩm lớp đất/than bùn sâu (10-20cm) — phản ánh hạn hán dài ngày.
4. `ISI`: Tốc độ lan truyền đám cháy ban đầu = f(FFMC, gió).
5. `BUI`: Tổng lượng nhiên liệu sẵn sàng cháy = f(DMC, DC).
6. `FWI`: Chỉ số cường độ cháy tổng hợp = f(ISI, BUI).

Vectorized across N_cells: chạy liên tục 9,800+ ngày (2000-01-01 .. 2026-11-16) trong ~1.5 giây.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_pipeline.core.physics.fwi_engine import FWIEngine

_DMC_DAY_LENGTH = np.array([11.5, 11.7, 12.0, 12.4, 12.8, 13.0, 12.9, 12.6, 12.2, 11.8, 11.5, 11.4], dtype=np.float64)
_DC_DAY_LENGTH = np.array([6.4, 7.0, 8.2, 9.6, 10.8, 11.4, 11.1, 10.2, 8.9, 7.7, 6.7, 6.2], dtype=np.float64)


def compute_fwi_panel_27y(
    dates: pd.DatetimeIndex,
    tmax_mat: np.ndarray,
    rh_mat: np.ndarray,
    wind_mat: np.ndarray,
    rain_mat: np.ndarray,
) -> dict[str, np.ndarray]:
    """Tính liên tục 6 chỉ số FWI trên ma trận `(T, N_cells)` không đứt quãng suốt 27 năm."""
    t_len, n_cells = tmax_mat.shape
    ffmc_arr = np.zeros((t_len, n_cells), dtype=np.float32)
    dmc_arr = np.zeros((t_len, n_cells), dtype=np.float32)
    dc_arr = np.zeros((t_len, n_cells), dtype=np.float32)
    isi_arr = np.zeros((t_len, n_cells), dtype=np.float32)
    bui_arr = np.zeros((t_len, n_cells), dtype=np.float32)
    fwi_arr = np.zeros((t_len, n_cells), dtype=np.float32)

    ffmc = np.full(n_cells, 85.0, dtype=np.float64)
    dmc = np.full(n_cells, 6.0, dtype=np.float64)
    dc = np.full(n_cells, 15.0, dtype=np.float64)
    months = dates.month.to_numpy(dtype=np.int32)

    for ti in range(t_len):
        t = tmax_mat[ti].astype(np.float64)
        rh = np.clip(rh_mat[ti].astype(np.float64), 1.0, 100.0)
        w = np.maximum(wind_mat[ti].astype(np.float64), 0.0)
        r = np.maximum(rain_mat[ti].astype(np.float64), 0.0)
        m_idx = months[ti] - 1

        # 1. FFMC
        mo = (147.2 * (101.0 - ffmc)) / (59.5 + ffmc)
        rf = np.maximum(r - 0.5, 0.0)
        has_rain = r > 0.5
        mr = np.where(
            mo <= 150.0,
            mo + 42.5 * rf * np.exp(-100.0 / np.maximum(251.0 - mo, 1e-3)) * (1.0 - np.exp(-6.93 / np.maximum(rf, 1e-6))),
            mo + 42.5 * rf * np.exp(-100.0 / np.maximum(251.0 - mo, 1e-3)) * (1.0 - np.exp(-6.93 / np.maximum(rf, 1e-6)))
            + 0.0015 * ((mo - 150.0) ** 2) * np.sqrt(rf),
        )
        mo = np.where(has_rain, np.minimum(mr, 250.0), mo)
        ed = 0.942 * (rh ** 0.679) + 11.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * rh))
        ew = 0.618 * (rh ** 0.753) + 10.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * rh))
        ko = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * np.sqrt(w) * (1.0 - (rh / 100.0) ** 8)
        kd = ko * 0.581 * np.exp(0.0365 * t)
        kl = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * np.sqrt(w) * (1.0 - ((100.0 - rh) / 100.0) ** 8)
        kw = kl * 0.581 * np.exp(0.0365 * t)
        m_next = np.where(mo > ed, ed + (mo - ed) * (10.0 ** (-kd)), np.where(mo < ew, ew - (ew - mo) * (10.0 ** (-kw)), mo))
        ffmc = np.clip(59.5 * (250.0 - m_next) / np.maximum(147.2 + m_next, 1e-3), 0.0, 101.0)

        # 2. DMC
        le = _DMC_DAY_LENGTH[m_idx]
        re = 0.92 * r - 1.27
        mo_dmc = 20.0 + np.exp(5.6348 - dmc / 43.43)
        b = np.where(dmc <= 33.0, 100.0 / (0.5 + 0.3 * dmc), np.where(dmc <= 65.0, 14.0 - 1.3 * np.log(np.maximum(dmc, 1.0)), 6.2 * np.log(np.maximum(dmc, 1.0)) - 17.2))
        mr_dmc = mo_dmc + 1000.0 * re / np.maximum(48.77 + b * re, 1e-3)
        pr_dmc = np.maximum(244.72 - 43.43 * np.log(np.maximum(mr_dmc - 20.0, 1e-3)), 0.0)
        dmc_r = np.where(r > 1.5, pr_dmc, dmc)
        k_dmc = 1.894 * np.maximum(t + 1.1, 0.0) * (100.0 - rh) * le * 1e-6
        dmc = np.maximum(dmc_r + 100.0 * k_dmc, 0.0)

        # 3. DC
        lf = _DC_DAY_LENGTH[m_idx]
        rd = 0.83 * r - 1.27
        qo = 800.0 * np.exp(-dc / 400.0)
        qr = qo + 3.937 * rd
        dr = np.maximum(400.0 * np.log(800.0 / np.maximum(qr, 1e-3)), 0.0)
        dc_r = np.where(r > 2.8, dr, dc)
        v_dc = np.maximum(0.36 * (t + 2.8) + lf, 0.0)
        dc = np.maximum(dc_r + 0.5 * v_dc, 0.0)

        # 4. ISI, BUI, FWI
        m_ffmc = (147.2 * (101.0 - ffmc)) / np.maximum(59.5 + ffmc, 1e-3)
        f_wind = np.exp(0.05039 * w)
        f_ffmc = 91.9 * np.exp(-0.1386 * m_ffmc) * (1.0 + (m_ffmc ** 5.31) / 4.93e7)
        isi = 0.208 * f_wind * f_ffmc
        bui = np.where(
            dmc <= 0.4 * dc,
            0.8 * dmc * dc / np.maximum(dmc + 0.4 * dc, 1e-3),
            dmc - (1.0 - 0.8 * dc / np.maximum(dmc + 0.4 * dc, 1e-3)) * (0.92 + (0.0114 * dmc) ** 1.7),
        )
        bui = np.maximum(bui, 0.0)
        fd = np.where(bui <= 80.0, 0.626 * (bui ** 0.809) + 2.0, 1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui)))
        bb = 0.1 * isi * fd
        fwi = np.where(bb <= 1.0, bb, np.exp(2.72 * ((0.434 * np.log(np.maximum(bb, 1e-6))) ** 0.647)))

        ffmc_arr[ti] = ffmc.astype(np.float32)
        dmc_arr[ti] = dmc.astype(np.float32)
        dc_arr[ti] = dc.astype(np.float32)
        isi_arr[ti] = isi.astype(np.float32)
        bui_arr[ti] = bui.astype(np.float32)
        fwi_arr[ti] = fwi.astype(np.float32)

    return {"ffmc": ffmc_arr, "dmc": dmc_arr, "dc": dc_arr, "isi": isi_arr, "bui": bui_arr, "fwi": fwi_arr}


def compute_fwi_series_for_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Tính chuỗi 6 chỉ số FWI cho DataFrame đơn lẻ."""
    out = df.sort_values(["grid_id", "date"]).copy()
    ffmc_list, dmc_list, dc_list, isi_list, bui_list, fwi_list = [], [], [], [], [], []
    for _, grp in out.groupby("grid_id", sort=False):
        ffmc, dmc, dc = 85.0, 6.0, 15.0
        for row in grp.itertuples(index=False):
            tmax = float(getattr(row, "t2m_max", 28.0))
            rh = float(getattr(row, "rh_min", 65.0))
            wind = float(getattr(row, "wind_kmh", 8.0))
            rain = float(getattr(row, "rain_mm", 0.0))
            month = int(pd.Timestamp(getattr(row, "date")).month)
            ffmc = FWIEngine.compute_ffmc(tmax, rh, wind, rain, ffmc_prev=ffmc)
            dmc = FWIEngine.compute_dmc(tmax, rh, rain, month=month, dmc_prev=dmc)
            dc = FWIEngine.compute_dc(tmax, rain, month=month, dc_prev=dc)
            isi = FWIEngine.compute_isi(ffmc, wind)
            bui = FWIEngine.compute_bui(dmc, dc)
            fwi = FWIEngine.compute_fwi(isi, bui)
            ffmc_list.append(ffmc); dmc_list.append(dmc); dc_list.append(dc)
            isi_list.append(isi); bui_list.append(bui); fwi_list.append(fwi)
    out["ffmc"], out["dmc"], out["dc"] = ffmc_list, dmc_list, dc_list
    out["isi"], out["bui"], out["fwi"] = isi_list, bui_list, fwi_list
    return out
