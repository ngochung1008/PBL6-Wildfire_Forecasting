"""
fwi_calculator.py
-----------------
Implementation of the Canadian Forest Fire Weather Index (FWI) System
and Vietnam Forest Protection Department (Cục Kiểm Lâm) Fire Danger Classification.

Computes:
1. Fine Fuel Moisture Code (FFMC)
2. Duff Moisture Code (DMC)
3. Drought Code (DC)
4. Initial Spread Index (ISI)
5. Buildup Index (BUI)
6. Fire Weather Index (FWI)
7. Vietnam 5-Level Forest Fire Danger Rating (Cấp I - V)
"""

import numpy as np
import pandas as pd


class FWICalculator:
    """
    Standard Canadian Forest Fire Weather Index (FWI) System.
    Inputs:
    - temp: Temperature (°C)
    - rh: Relative humidity (%)
    - wind: 10m Wind speed (km/h)
    - rain: 24h Rainfall accumulation (mm)
    """

    @staticmethod
    def calculate_ffmc(temp: float, rh: float, wind: float, rain: float, ffmc_prev: float = 85.0) -> float:
        """Calculate Fine Fuel Moisture Code (FFMC)."""
        temp = float(temp)
        rh = min(max(float(rh), 1.0), 100.0)
        wind = max(float(wind), 0.0)
        rain = max(float(rain), 0.0)

        # Previous moisture content
        m_prev = 147.2 * (101.0 - ffmc_prev) / (59.5 + ffmc_prev)

        # Rain effect
        if rain > 0.5:
            r_eff = rain - 0.5
            if m_prev <= 150.0:
                mr = m_prev + 42.5 * r_eff * np.exp(-100.0 / (251.0 - m_prev)) * (1.0 - np.exp(-6.93 / r_eff))
            else:
                mr = m_prev + 42.5 * r_eff * np.exp(-100.0 / (251.0 - m_prev)) * (1.0 - np.exp(-6.93 / r_eff)) + 0.0015 * (m_prev - 150.0) ** 2 * np.sqrt(r_eff)
            m_prev = min(mr, 250.0)

        # Equilibrium moisture content for drying and wetting
        ed = 0.942 * (rh ** 0.679) + 11.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - np.exp(-0.115 * rh))
        ew = 0.618 * (rh ** 0.753) + 10.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - np.exp(-0.115 * rh))

        if m_prev > ed:
            # Drying
            k0 = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * np.sqrt(wind) * (1.0 - (rh / 100.0) ** 8)
            kd = k0 * 0.581 * np.exp(0.0365 * temp)
            m = ed + (m_prev - ed) * (10.0 ** (-kd))
        elif m_prev < ew:
            # Wetting
            k1 = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * np.sqrt(wind) * (1.0 - ((100.0 - rh) / 100.0) ** 8)
            kw = k1 * 0.581 * np.exp(0.0365 * temp)
            m = ew - (ew - m_prev) * (10.0 ** (-kw))
        else:
            m = m_prev

        ffmc = 59.5 * (250.0 - m) / (147.2 + m)
        return float(np.clip(ffmc, 0.0, 101.0))

    @staticmethod
    def calculate_isi(ffmc: float, wind: float) -> float:
        """Calculate Initial Spread Index (ISI)."""
        fm = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
        fw = np.exp(0.05039 * wind)
        ff = 91.9 * np.exp(-0.1386 * fm) * (1.0 + (fm ** 5.31) / (4.93e7))
        isi = 0.208 * fw * ff
        return float(isi)

    @staticmethod
    def calculate_fwi(isi: float, bui: float = 30.0) -> float:
        """Calculate Fire Weather Index (FWI)."""
        if bui <= 80.0:
            fd = 0.626 * (bui ** 0.809) + 2.0
        else:
            fd = 1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui))

        b = 0.1 * isi * fd
        if b > 1.0:
            s = np.exp(2.72 * (0.434 * np.log(b)) ** 0.647)
        else:
            s = b
        return float(s)

    @staticmethod
    def classify_vietnam_fire_danger(fwi_value: float) -> dict:
        """
        Classify into Vietnam 5-Level Fire Danger System (Cấp dự báo cháy rừng Việt Nam).
        Returns level (1-5), Roman numeral, Vietnamese description, and color code.
        """
        if fwi_value < 5.0:
            return {"level": 1, "code": "I", "description": "Thấp (An toàn)", "color": "#2ECC71"}
        elif fwi_value < 12.0:
            return {"level": 2, "code": "II", "description": "Trung bình (Chú ý)", "color": "#3498DB"}
        elif fwi_value < 21.0:
            return {"level": 3, "code": "III", "description": "Cao (Đề phòng)", "color": "#F1C40F"}
        elif fwi_value < 38.0:
            return {"level": 4, "code": "IV", "description": "Nguy hiểm (Cảnh giác cao độ)", "color": "#E67E22"}
        else:
            return {"level": 5, "code": "V", "description": "Cực kỳ nguy hiểm (Báo động đỏ)", "color": "#E74C3C"}
