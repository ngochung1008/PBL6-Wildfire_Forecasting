"""Đo số ngày để chỉ số FWI quên giá trị khởi tạo.

So chuỗi chạy liên tục từ 2021-01-01 với chuỗi khởi tạo lại ngày 2022-01-01. Một chỉ số coi là ổn định
từ ngày đầu tiên mà 99% ô lệch dưới 5% (hoặc dưới 0,5 đơn vị). Kết quả dùng cho FWI_SPINUP_DAYS.

    python scripts/measure_fwi_spinup.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features.build_dataset import build

RESTART = "2022-01-01"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full = build(date(2021, 1, 1), date(2022, 12, 31))
    full = full[full["date"] >= RESTART].reset_index(drop=True)
    restart = build(date.fromisoformat(RESTART), date(2022, 12, 31))
    for key in ("ffmc", "isi", "dmc", "fwi", "bui", "dc"):
        diff = np.abs(full[key] - restart[key])
        close = ((diff / full[key].abs().clip(lower=1) < 0.05) | (diff < 0.5)).groupby(full["date"]).mean()
        first = close[close >= 0.99].index.min()
        print(f"{key}: ổn định sau {(pd.Timestamp(first) - pd.Timestamp(RESTART)).days} ngày")


if __name__ == "__main__":
    main()
