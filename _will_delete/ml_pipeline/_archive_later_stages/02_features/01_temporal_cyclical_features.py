"""ml_pipeline/02_features/01_temporal_cyclical_features.py
-----------------------------------------------------------
Chuyên đề 1: Đặc trưng Chu kỳ Thời gian & Mùa khô Theo Vùng Sinh thái Việt Nam.

Ý nghĩa vật lý & khí hậu:
- Mã hóa ngày trong năm (DOY: 1..366) bằng `sin_doy`, `cos_doy` để bảo toàn tính liên tục qua giao thừa.
- `is_dry_season_vn`: Mùa khô cao điểm cháy rừng đặc thù từng vùng sinh thái Việt Nam:
  + Tây Nguyên (`tay_nguyen`) & Đông Nam Bộ (`dong_nam_bo`): Tháng 12 – 4.
  + Bắc Trung Bộ (`bac_trung_bo`) & Tây Bắc (`tay_bac`): Tháng 3 – 7 (hiệu ứng gió Lào khô nóng).
  + Đông Bắc (`dong_bac`) & khác (`other`): Tháng 11 – 4.

Đầu vào: DataFrame hoặc mảng ngày `dates` + `ecoregion`.
Đầu ra: `sin_doy`, `cos_doy`, `is_dry_season_vn`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_DRY_MONTHS_BY_ECO: dict[str, tuple[int, ...]] = {
    "tay_nguyen": (12, 1, 2, 3, 4),
    "dong_nam_bo": (12, 1, 2, 3, 4),
    "bac_trung_bo": (3, 4, 5, 6, 7),
    "tay_bac": (3, 4, 5, 6, 7),
    "dong_bac": (11, 12, 1, 2, 3, 4),
    "other": (12, 1, 2, 3, 4, 5),
}


def compute_dry_season_matrix(months: np.ndarray, ecoregions: np.ndarray) -> np.ndarray:
    """Tính cờ mùa khô (T, N_cells) theo từng vùng sinh thái Việt Nam."""
    out = np.zeros((len(months), len(ecoregions)), dtype=np.int8)
    for eco, dry_months in _DRY_MONTHS_BY_ECO.items():
        col_mask = ecoregions == eco
        if col_mask.any():
            m_mask = np.isin(months, dry_months)[:, None]
            out[:, col_mask] = m_mask.astype(np.int8)
    return out


def build_temporal_cyclical_features(df: pd.DataFrame, date_col: str = "issue_date") -> pd.DataFrame:
    """Tính đặc trưng chu kỳ ngày trong năm và mùa khô đặc trưng theo vùng sinh thái VN."""
    out = df.copy()
    col = date_col if date_col in out.columns else "date"
    dt = pd.to_datetime(out[col], errors="coerce")

    doy = dt.dt.dayofyear.fillna(1).to_numpy(dtype=np.float32)
    angle = 2.0 * np.pi * doy / 365.25
    out["sin_doy"] = np.sin(angle).astype(np.float32)
    out["cos_doy"] = np.cos(angle).astype(np.float32)

    months = dt.dt.month.fillna(1).to_numpy(dtype=np.int32)
    if "ecoregion" in out.columns:
        ecos = out["ecoregion"].astype(str).to_numpy()
        dry = np.zeros(len(out), dtype=np.int8)
        for eco, dry_months in _DRY_MONTHS_BY_ECO.items():
            m = ecos == eco
            if m.any():
                dry[m] = np.isin(months[m], dry_months).astype(np.int8)
        out["is_dry_season_vn"] = dry
    else:
        out["is_dry_season_vn"] = np.isin(months, [12, 1, 2, 3, 4, 5, 6, 7]).astype(np.int8)

    return out
