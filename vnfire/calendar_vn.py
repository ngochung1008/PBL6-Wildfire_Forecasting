"""Vietnamese lunisolar calendar + cultural / socio-economic calendar features.

These features are *known in advance* for any target day, so they are valid at every forecast lead.

Lunar conversion: Hồ Ngọc Đức's astronomical algorithm (public domain, used by most Vietnamese calendar
software), with the Vietnam time zone UTC+7 — which is what makes the Vietnamese calendar differ from the
Chinese one in some years (e.g. Tết 1985, 2007).

Cultural windows (see docs/v4/DATA_SOURCES_AND_CITATIONS.md for references):
  * Tết Nguyên Đán — mass travel, ancestor rituals, incense/votive burning, fireworks
  * Tiết Thanh minh (sun longitude 15°–30°, ~5–20 April) — grave visiting / sweeping (tảo mộ), burning of
    votive paper and weeds at hillside graves that often border forest plantations
  * Rằm tháng Bảy (lunar 7/15, Vu Lan / Xá tội vong nhân) — votive paper burning
  * Mùng 1 / Rằm hằng tháng — incense at pagodas/graves
  * 24 solar terms (tiết khí) — the traditional agricultural calendar that times land preparation (and thus
    swidden / field burning) in Vietnam
  * Public holidays (Tết Dương lịch, Giỗ Tổ 10/3 âm lịch, 30/4, 1/5, 2/9) and weekends — leisure travel to forests
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

TZ = 7.0
PI = math.pi

SOLAR_TERMS_VI = [
    "Xuân phân", "Thanh minh", "Cốc vũ", "Lập hạ", "Tiểu mãn", "Mang chủng",
    "Hạ chí", "Tiểu thử", "Đại thử", "Lập thu", "Xử thử", "Bạch lộ",
    "Thu phân", "Hàn lộ", "Sương giáng", "Lập đông", "Tiểu tuyết", "Đại tuyết",
    "Đông chí", "Tiểu hàn", "Đại hàn", "Lập xuân", "Vũ thủy", "Kinh trập",
]  # index = floor(sun_longitude / 15°)


# ----------------------------------------------------------------------------- Hồ Ngọc Đức algorithm
def jd_from_date(dd: int, mm: int, yy: int) -> int:
    a = (14 - mm) // 12
    y = yy + 4800 - a
    m = mm + 12 * a - 3
    jd = dd + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    if jd < 2299161:
        jd = dd + (153 * m + 2) // 5 + 365 * y + y // 4 - 32083
    return jd


def _new_moon(k: int) -> float:
    T = k / 1236.85
    T2, T3 = T * T, T * T * T
    dr = PI / 180
    jd1 = 2415020.75933 + 29.53058868 * k + 0.0001178 * T2 - 0.000000155 * T3
    jd1 += 0.00033 * math.sin((166.56 + 132.87 * T - 0.009173 * T2) * dr)
    M = 359.2242 + 29.10535608 * k - 0.0000333 * T2 - 0.00000347 * T3
    Mpr = 306.0253 + 385.81691806 * k + 0.0107306 * T2 + 0.00001236 * T3
    F = 21.2964 + 390.67050646 * k - 0.0016528 * T2 - 0.00000239 * T3
    C1 = (0.1734 - 0.000393 * T) * math.sin(M * dr) + 0.0021 * math.sin(2 * dr * M)
    C1 = C1 - 0.4068 * math.sin(Mpr * dr) + 0.0161 * math.sin(dr * 2 * Mpr)
    C1 = C1 - 0.0004 * math.sin(dr * 3 * Mpr)
    C1 = C1 + 0.0104 * math.sin(dr * 2 * F) - 0.0051 * math.sin(dr * (M + Mpr))
    C1 = C1 - 0.0074 * math.sin(dr * (M - Mpr)) + 0.0004 * math.sin(dr * (2 * F + M))
    C1 = C1 - 0.0004 * math.sin(dr * (2 * F - M)) - 0.0006 * math.sin(dr * (2 * F + Mpr))
    C1 = C1 + 0.0010 * math.sin(dr * (2 * F - Mpr)) + 0.0005 * math.sin(dr * (2 * Mpr + M))
    if T < -11:
        deltat = 0.001 + 0.000839 * T + 0.0002261 * T2 - 0.00000845 * T3 - 0.000000081 * T * T3
    else:
        deltat = -0.000278 + 0.000265 * T + 0.000262 * T2
    return jd1 + C1 - deltat


def _new_moon_day(k: int, tz: float = TZ) -> int:
    return math.floor(_new_moon(k) + 0.5 + tz / 24)


def sun_longitude_rad(jdn: float) -> float:
    T = (jdn - 2451545.0) / 36525
    T2 = T * T
    dr = PI / 180
    M = 357.52910 + 35999.05030 * T - 0.0001559 * T2 - 0.00000048 * T * T2
    L0 = 280.46645 + 36000.76983 * T + 0.0003032 * T2
    DL = (1.914600 - 0.004817 * T - 0.000014 * T2) * math.sin(dr * M)
    DL += (0.019993 - 0.000101 * T) * math.sin(dr * 2 * M) + 0.000290 * math.sin(dr * 3 * M)
    L = (L0 + DL) * dr
    return L - PI * 2 * math.floor(L / (PI * 2))


def _sun_longitude_sector(day_number: int, tz: float = TZ) -> int:
    return math.floor(sun_longitude_rad(day_number - 0.5 - tz / 24) / PI * 6)


def _lunar_month11(yy: int, tz: float = TZ) -> int:
    off = jd_from_date(31, 12, yy) - 2415021
    k = math.floor(off / 29.530588853)
    nm = _new_moon_day(k, tz)
    if _sun_longitude_sector(nm, tz) >= 9:
        nm = _new_moon_day(k - 1, tz)
    return nm


def _leap_month_offset(a11: int, tz: float = TZ) -> int:
    k = math.floor((a11 - 2415021.076998695) / 29.530588853 + 0.5)
    i = 1
    arc = _sun_longitude_sector(_new_moon_day(k + i, tz), tz)
    while True:
        last = arc
        i += 1
        arc = _sun_longitude_sector(_new_moon_day(k + i, tz), tz)
        if not (arc != last and i < 14):
            break
    return i - 1


@lru_cache(maxsize=None)
def solar_to_lunar(d: date, tz: float = TZ) -> tuple[int, int, int, int]:
    """Return (lunar_day, lunar_month, lunar_year, is_leap_month) for a Vietnam calendar date."""
    day_number = jd_from_date(d.day, d.month, d.year)
    k = math.floor((day_number - 2415021.076998695) / 29.530588853)
    month_start = _new_moon_day(k + 1, tz)
    if month_start > day_number:
        month_start = _new_moon_day(k, tz)
    a11 = _lunar_month11(d.year, tz)
    b11 = a11
    if a11 >= month_start:
        lunar_year = d.year
        a11 = _lunar_month11(d.year - 1, tz)
    else:
        lunar_year = d.year + 1
        b11 = _lunar_month11(d.year + 1, tz)
    lunar_day = day_number - month_start + 1
    diff = math.floor((month_start - a11) / 29)
    leap = 0
    lunar_month = diff + 11
    if b11 - a11 > 365:
        leap_diff = _leap_month_offset(a11, tz)
        if diff >= leap_diff:
            lunar_month = diff + 10
            if diff == leap_diff:
                leap = 1
    if lunar_month > 12:
        lunar_month -= 12
    if lunar_month >= 11 and diff < 4:
        lunar_year -= 1
    return int(lunar_day), int(lunar_month), int(lunar_year), int(leap)


def sun_longitude_deg(d: date, hour_local: float = 12.0) -> float:
    jd = jd_from_date(d.day, d.month, d.year) - 0.5 + (hour_local - TZ) / 24.0
    return math.degrees(sun_longitude_rad(jd))


@lru_cache(maxsize=None)
def tet_date(lunar_year: int) -> date:
    """Gregorian date of Tết (lunar 1/1) for the given lunar year."""
    d = date(lunar_year, 1, 15)
    while d <= date(lunar_year, 2, 25):
        ld, lm, ly, leap = solar_to_lunar(d)
        if ld == 1 and lm == 1 and leap == 0:
            return d
        d += timedelta(days=1)
    raise ValueError(f"Tết not found for {lunar_year}")


def lunar_to_solar_in_year(lunar_day: int, lunar_month: int, solar_year: int) -> date | None:
    """First Gregorian date in `solar_year` whose (non-leap) lunar date is (lunar_day, lunar_month)."""
    d = date(solar_year, 1, 1)
    end = date(solar_year, 12, 31)
    while d <= end:
        ld, lm, _, leap = solar_to_lunar(d)
        if ld == lunar_day and lm == lunar_month and leap == 0:
            return d
        d += timedelta(days=1)
    return None


# ----------------------------------------------------------------------------- holidays
def public_holidays(year: int) -> set[date]:
    """Official public holidays (days off) relevant for travel to forests. Tết: 29/12 or 30/12 -> mùng 5."""
    out: set[date] = {date(year, 1, 1), date(year, 4, 30), date(year, 5, 1), date(year, 9, 2)}
    if year >= 2021:
        out.add(date(year, 9, 1) if date(year, 9, 1).weekday() < 5 else date(year, 9, 3))
    t = tet_date(year)
    for k in range(-1, 5):
        out.add(t + timedelta(days=k))
    hv = lunar_to_solar_in_year(10, 3, year)  # Giỗ Tổ Hùng Vương
    if hv:
        out.add(hv)
    return out


# ----------------------------------------------------------------------------- feature table
def calendar_features(dates: pd.DatetimeIndex | list[date]) -> pd.DataFrame:
    """Calendar/cultural features for a list of Vietnam-local dates (index = date)."""
    ds = [pd.Timestamp(d).date() for d in dates]
    years = sorted({d.year for d in ds} | {d.year + 1 for d in ds} | {d.year - 1 for d in ds})
    tets = {y: tet_date(y) for y in years if 1901 <= y <= 2199}
    hol: set[date] = set()
    for y in years:
        if 1901 <= y <= 2199:
            hol |= public_holidays(y)

    rows = []
    for d in ds:
        ld, lm, _, leap = solar_to_lunar(d)
        # signed distance to nearest Tết
        cands = [(d - tets[y]).days for y in (d.year - 1, d.year, d.year + 1) if y in tets]
        dt = min(cands, key=abs)
        slon = sun_longitude_deg(d)
        term = int(slon // 15) % 24
        rows.append(
            {
                "date": pd.Timestamp(d),
                "lunar_day": ld,
                "lunar_month": lm,
                "lunar_leap": leap,
                "days_from_tet": dt,
                "tet_window": int(-10 <= dt <= 15),
                "solar_term": term,
                "sun_longitude": slon,
                "thanh_minh_term": int(15.0 <= slon < 30.0),
                "ram_thang_bay_window": int(lm == 7 and leap == 0 and 10 <= ld <= 16),
                "mung1_or_ram": int(ld in (1, 15)),
                "is_weekend": int(d.weekday() >= 5),
                "is_public_holiday": int(d in hol),
                "doy_sin": math.sin(2 * PI * d.timetuple().tm_yday / 365.25),
                "doy_cos": math.cos(2 * PI * d.timetuple().tm_yday / 365.25),
                "month": d.month,
            }
        )
    df = pd.DataFrame(rows).set_index("date")
    # holiday bridge: 1 day before/after a holiday or weekend adjacent to holiday
    h = df["is_public_holiday"].to_numpy()
    w = df["is_weekend"].to_numpy()
    off = np.maximum(h, w)
    bridge = np.zeros_like(off)
    bridge[1:] |= off[:-1] & h[:-1]
    bridge[:-1] |= off[1:] & h[1:]
    df["holiday_or_weekend"] = off.astype(np.int8)
    df["holiday_bridge"] = (bridge & (1 - off)).astype(np.int8)
    for c in df.columns:
        if c not in ("sun_longitude", "doy_sin", "doy_cos"):
            df[c] = df[c].astype(np.int16)
        else:
            df[c] = df[c].astype(np.float32)
    return df


if __name__ == "__main__":
    for y in (2007, 2020, 2023, 2024, 2025, 2026, 2027):
        print(y, "Tết =", tet_date(y))
    print(solar_to_lunar(date(2026, 10, 1)))
    print(calendar_features(pd.date_range("2026-04-01", "2026-04-08")).T)
