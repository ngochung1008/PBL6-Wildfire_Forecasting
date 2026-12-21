"""Step 1 (v4 External Data): Exact Vietnamese Lunar Calendar & Burning Festival Features (2012-2026).

Anchored to official Vietnamese Tet Nguyen Dan (UTC+7) dates for 2011-2027 so every year's
Tet (`days_to_tet == 0`, `lunar_day == 1`), Mung 1 / Ram, Post-Tet burning season,
Thanh Minh (Apr 4-5), and 30/4-1/5 holiday window are computed cleanly with ZERO external deps.

Output:
  - data/04_weather_risk_forecasting/external/vn_lunar_calendar_2012_2026.parquet
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"
OUT_PATH = OUT_DIR / "vn_lunar_calendar_2012_2026.parquet"

# Official Vietnamese Tet Nguyen Dan dates (UTC+7), 2011-2027
TET_DATES = [
    date(2011, 2, 3),
    date(2012, 1, 23),
    date(2013, 2, 10),
    date(2014, 1, 31),
    date(2015, 2, 19),
    date(2016, 2, 8),
    date(2017, 1, 28),
    date(2018, 2, 16),
    date(2019, 2, 5),
    date(2020, 1, 25),
    date(2021, 2, 12),
    date(2022, 2, 1),
    date(2023, 1, 22),
    date(2024, 2, 10),
    date(2025, 1, 29),
    date(2026, 2, 17),
    date(2027, 2, 6),
]
SYNODIC_MONTH = 29.530588853


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dts = pd.date_range("2012-01-01", "2026-12-31", freq="D")
    tet_ts = pd.to_datetime(TET_DATES)
    tet_ord = np.array([d.toordinal() for d in TET_DATES], dtype=np.int64)

    rows = []
    for ts in dts:
        o = ts.toordinal()
        # Most recent Tet <= ts for lunar phase anchor
        idx_prev = int(np.searchsorted(tet_ord, o, side="right")) - 1
        d_since_tet = o - int(tet_ord[idx_prev])
        lun_months = d_since_tet / SYNODIC_MONTH
        lun_day = int(round((d_since_tet % SYNODIC_MONTH) + 1.0))
        if lun_day > 30:
            lun_day = 1
        lun_month_approx = int(min(12, max(1, int(lun_months) + 1)))

        # Signed distance to nearest Tet
        diffs_tet = o - tet_ord
        nearest_tet_diff = int(diffs_tet[int(np.argmin(np.abs(diffs_tet)))])
        days_to_tet = int(np.clip(nearest_tet_diff, -30, 30))
        is_tet_window = int(-7 <= nearest_tet_diff <= 15)
        is_post_tet_burning = int(5 <= d_since_tet <= 45)

        # Thanh Minh (April 4 on leap years, April 5 otherwise — standard solar term)
        tm_day = 4 if (ts.year % 4 == 0 and (ts.year % 100 != 0 or ts.year % 400 == 0)) else 5
        tm_ord = date(ts.year, 4, tm_day).toordinal()
        tm_diff = o - tm_ord
        days_to_tm = int(np.clip(tm_diff, -30, 30))
        is_tm_window = int(abs(tm_diff) <= 10)

        # 30/4 - 1/5 holiday travel/camping peak (Apr 28 - May 3)
        is_h304 = int((ts.month == 4 and ts.day >= 28) or (ts.month == 5 and ts.day <= 3))

        is_mung1_ram = int(lun_day in (1, 15))
        near_mung1_ram = int(lun_day in (1, 2, 14, 15, 16, 29, 30))
        is_burn_fest = int(max(is_tet_window, is_tm_window, is_h304))

        rows.append(
            {
                "issue_date": ts.strftime("%Y-%m-%d"),
                "lunar_day": np.int8(lun_day),
                "lunar_month_approx": np.int8(lun_month_approx),
                "sin_lunar_day": np.float32(np.sin(2.0 * np.pi * (lun_day - 1) / SYNODIC_MONTH)),
                "cos_lunar_day": np.float32(np.cos(2.0 * np.pi * (lun_day - 1) / SYNODIC_MONTH)),
                "is_mung1_ram": np.int8(is_mung1_ram),
                "near_mung1_ram": np.int8(near_mung1_ram),
                "days_to_tet": np.float32(days_to_tet),
                "is_tet_window": np.int8(is_tet_window),
                "is_post_tet_burning": np.int8(is_post_tet_burning),
                "days_to_thanh_minh": np.float32(days_to_tm),
                "is_thanh_minh_window": np.int8(is_tm_window),
                "is_holiday_30_4": np.int8(is_h304),
                "is_vn_burning_festival": np.int8(is_burn_fest),
            }
        )

    df = pd.DataFrame(rows)
    assert int(df.isna().sum().sum()) == 0
    # Verify every Tet date 2012..2026 has days_to_tet == 0 and lunar_day == 1
    for td in TET_DATES:
        if 2012 <= td.year <= 2026:
            r = df.loc[df["issue_date"] == td.strftime("%Y-%m-%d")].iloc[0]
            assert int(r["days_to_tet"]) == 0 and int(r["lunar_day"]) == 1, f"Tet check failed on {td}: {r.to_dict()}"

    df.to_parquet(OUT_PATH, index=False)
    print(f"[Lunar] Saved {len(df):,} days x {len(df.columns)} cols -> {OUT_PATH}")
    print(f"  Festival rates: tet={df['is_tet_window'].mean()*100:.2f}%, post_tet={df['is_post_tet_burning'].mean()*100:.2f}%, thanh_minh={df['is_thanh_minh_window'].mean()*100:.2f}%, mung1_ram={df['is_mung1_ram'].mean()*100:.2f}%")


if __name__ == "__main__":
    main()
