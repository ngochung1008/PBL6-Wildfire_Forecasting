"""src/core/physics/fwi_engine.py
--------------------------------
Động cơ vật lý khí quyển FWI: Tính toán chỉ số FWI và phân cấp theo chuẩn Cục Kiểm Lâm Việt Nam.
"""

from __future__ import annotations

import numpy as np


class FWIEngine:
    """Động cơ tính toán chỉ số FWI và phân cấp nguy cơ cháy rừng."""

    @staticmethod
    def compute_ffmc(temp: float, rh: float, wind_kmh: float, rain_mm: float, ffmc_prev: float = 85.0) -> float:
        temp = float(temp)
        rh = float(np.clip(rh, 1.0, 100.0))
        wind = max(float(wind_kmh), 0.0)
        rain = max(float(rain_mm), 0.0)

        m_prev = 147.2 * (101.0 - ffmc_prev) / (59.5 + ffmc_prev)

        if rain > 0.5:
            r_eff = rain - 0.5
            if m_prev <= 150.0:
                mr = m_prev + 42.5 * r_eff * np.exp(-100.0 / (251.0 - m_prev)) * (1.0 - np.exp(-6.93 / r_eff))
            else:
                mr = (
                    m_prev
                    + 42.5 * r_eff * np.exp(-100.0 / (251.0 - m_prev)) * (1.0 - np.exp(-6.93 / r_eff))
                    + 0.0015 * ((m_prev - 150.0) ** 2) * np.sqrt(r_eff)
                )
            m_prev = min(mr, 250.0)

        ed = 0.942 * (rh**0.679) + 11.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - np.exp(-0.115 * rh))
        ew = 0.618 * (rh**0.753) + 10.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - np.exp(-0.115 * rh))

        if m_prev > ed:
            k0 = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * np.sqrt(wind) * (1.0 - (rh / 100.0) ** 8)
            kd = k0 * 0.581 * np.exp(0.0365 * temp)
            m = ed + (m_prev - ed) * (10.0 ** (-kd))
        elif m_prev < ew:
            k1 = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * np.sqrt(wind) * (
                1.0 - ((100.0 - rh) / 100.0) ** 8
            )
            kw = k1 * 0.581 * np.exp(0.0365 * temp)
            m = ew - (ew - m_prev) * (10.0 ** (-kw))
        else:
            m = m_prev

        ffmc = 59.5 * (250.0 - m) / (147.2 + m)
        return float(np.clip(ffmc, 0.0, 101.0))

    @staticmethod
    def compute_dmc(temp: float, rh: float, rain_mm: float, dmc_prev: float = 15.0, month: int = 3) -> float:
        le_table = (6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0)
        le = le_table[max(0, min(11, int(month) - 1))]
        t_eff = max(float(temp), -1.1)
        rh_c = float(np.clip(rh, 1.0, 100.0))
        rain = max(float(rain_mm), 0.0)
        p0 = max(float(dmc_prev), 0.0)

        if rain > 1.5:
            re = 0.92 * rain - 1.27
            mo = 20.0 + np.exp(5.6348 - p0 / 43.43)
            if p0 <= 33.0:
                b = 100.0 / (0.5 + 0.3 * p0)
            elif p0 <= 65.0:
                b = 14.0 - 1.3 * np.log(p0)
            else:
                b = 6.2 * np.log(p0) - 17.2
            mr = mo + 1000.0 * re / (48.77 + b * re)
            p0 = max(244.72 - 43.43 * np.log(max(mr - 20.0, 1e-3)), 0.0)

        k = 1.894 * (t_eff + 1.1) * (100.0 - rh_c) * le * 1e-6
        return float(max(p0 + 100.0 * k, 0.0))

    @staticmethod
    def compute_dc(temp: float, rain_mm: float, dc_prev: float = 120.0, month: int = 3) -> float:
        lf_table = (-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6)
        lf = lf_table[max(0, min(11, int(month) - 1))]
        t_eff = max(float(temp), -2.8)
        rain = max(float(rain_mm), 0.0)
        d0 = max(float(dc_prev), 0.0)

        if rain > 2.8:
            rd = 0.83 * rain - 1.27
            qo = 800.0 * np.exp(-d0 / 400.0)
            qr = qo + 3.937 * rd
            d0 = max(400.0 * np.log(800.0 / max(qr, 1e-3)), 0.0)

        v = max(0.36 * (t_eff + 2.8) + lf, 0.0)
        return float(max(d0 + 0.5 * v, 0.0))

    @staticmethod
    def compute_bui(dmc: float, dc: float) -> float:
        p = max(float(dmc), 0.0)
        d = max(float(dc), 0.0)
        if p <= 0.0 and d <= 0.0:
            return 0.0
        if p <= 0.4 * d:
            u = 0.8 * p * d / max(p + 0.4 * d, 1e-6)
        else:
            u = p - (1.0 - 0.8 * d / max(p + 0.4 * d, 1e-6)) * (0.92 + (0.0114 * p) ** 1.7)
        return float(max(u, 0.0))

    @staticmethod
    def compute_isi(ffmc: float, wind_kmh: float) -> float:
        fm = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
        fw = np.exp(0.05039 * wind_kmh)
        ff = 91.9 * np.exp(-0.1386 * fm) * (1.0 + (fm**5.31) / 4.93e7)
        return float(0.208 * fw * ff)

    @staticmethod
    def compute_fwi(isi: float, bui: float = 30.0) -> float:
        if bui <= 80.0:
            fd = 0.626 * (bui**0.809) + 2.0
        else:
            fd = 1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui))

        b = 0.1 * isi * fd
        if b > 1.0:
            return float(np.exp(2.72 * (0.434 * np.log(b)) ** 0.647))
        return float(b)

    @staticmethod
    def classify_fpd_vietnam(fwi_value: float) -> dict:
        if fwi_value < 5.0:
            return {"level": 1, "code": "Cấp I", "name": "Thấp", "color": "#2ECC71", "action": "An toàn"}
        elif fwi_value < 12.0:
            return {"level": 2, "code": "Cấp II", "name": "Trung bình", "color": "#3498DB", "action": "Chú ý phòng cháy"}
        elif fwi_value < 21.0:
            return {"level": 3, "code": "Cấp III", "name": "Cao", "color": "#F1C40F", "action": "Đề phòng cao độ"}
        elif fwi_value < 38.0:
            return {"level": 4, "code": "Cấp IV", "name": "Nguy hiểm", "color": "#E67E22", "action": "Cảnh giác, sẵn sàng chữa cháy"}
        else:
            return {"level": 5, "code": "Cấp V", "name": "Cực kỳ nguy hiểm", "color": "#E74C3C", "action": "Nghiêm cấm dùng lửa trong rừng"}
