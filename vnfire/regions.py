"""8 vùng kinh tế – xã hội của Việt Nam, gán theo tỉnh cũ (63 tỉnh, cột ``province_name`` của lưới 0,1°).

Dùng cho đặc trưng cấp vùng của v5, trọng số huấn luyện theo vùng, ngưỡng theo vùng và báo cáo chẩn đoán.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIONS: dict[str, list[str]] = {
    "Tây Bắc": ["LaiChâu", "ĐiệnBiên", "SơnLa", "HoàBình"],
    "Đông Bắc": ["HàGiang", "CaoBằng", "BắcKạn", "LạngSơn", "TuyênQuang", "TháiNguyên", "PhúThọ", "BắcGiang", "QuảngNinh",
                 "LàoCai", "YênBái"],
    "ĐB sông Hồng": ["HàNội", "VĩnhPhúc", "BắcNinh", "HảiDương", "HảiPhòng", "HưngYên", "TháiBình", "HàNam", "NamĐịnh",
                     "NinhBình"],
    "Bắc Trung Bộ": ["ThanhHóa", "NghệAn", "HàTĩnh", "QuảngBình", "QuảngTrị", "ThừaThiênHuế"],
    "Nam Trung Bộ": ["ĐàNẵng", "QuảngNam", "QuảngNgãi", "BìnhĐịnh", "PhúYên", "KhánhHòa", "NinhThuận", "BìnhThuận"],
    "Tây Nguyên": ["KonTum", "GiaLai", "ĐắkLắk", "ĐắkNông", "LâmĐồng"],
    "Đông Nam Bộ": ["BìnhPhước", "TâyNinh", "BìnhDương", "ĐồngNai", "BàRịa-VũngTàu", "HồChíMinh"],
    "ĐBSCL": ["LongAn", "TiềnGiang", "BếnTre", "TràVinh", "VĩnhLong", "ĐồngTháp", "AnGiang", "KiênGiang", "CầnThơ",
              "HậuGiang", "SócTrăng", "BạcLiêu", "CàMau"],
}
REGION_NAMES = list(REGIONS)
NORTH = ["Tây Bắc", "Đông Bắc", "ĐB sông Hồng", "Bắc Trung Bộ"]


def region_names_of(grid: pd.DataFrame) -> np.ndarray:
    lut = {p: r for r, ps in REGIONS.items() for p in ps}
    reg = grid["province_name"].map(lut)
    missing = grid.loc[reg.isna(), "province_name"].unique()
    if len(missing):
        raise ValueError(f"tỉnh chưa gán vùng: {missing}")
    return reg.to_numpy()


def region_codes_of(grid: pd.DataFrame) -> np.ndarray:
    names = region_names_of(grid)
    code = {r: i for i, r in enumerate(REGION_NAMES)}
    return np.array([code[r] for r in names], dtype=np.int16)
