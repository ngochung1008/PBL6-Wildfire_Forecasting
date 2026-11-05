"""Đối chiếu danh sách vụ cháy với điểm nhiệt FIRMS.

Dùng để so sánh các quy tắc gán nhãn: với mỗi vụ cháy, đếm số điểm nhiệt quanh vị trí và
thời gian của vụ, rồi xem mỗi quy tắc giữ lại bao nhiêu điểm.

    python scripts/match_fire_events.py --firms data/raw/firms_all.csv --rule-cols rule_r1 rule_r2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVENTS = ROOT / "data" / "events" / "fire_events_vietnam.json"
RADIUS_KM = {"xã": 15.0, "huyện": 30.0}
USABLE_LEVELS = {"A", "B"}


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((phi2 - phi1) / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def match_events(
    events: list[dict],
    firms: pd.DataFrame,
    window_days: int = 1,
    rule_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Trả về một dòng cho mỗi vụ đủ điều kiện đối chiếu.

    Bỏ qua vụ chưa có tọa độ, vụ cấp C và vụ chỉ định vị được đến cấp tỉnh, vì bán kính
    đủ rộng để chứa cả tỉnh sẽ khớp với điểm nhiệt không liên quan.
    """
    dates = pd.to_datetime(firms["acq_date"])
    rows = []
    for event in events:
        radius = RADIUS_KM.get(event.get("location_precision") or "")
        if event.get("lat") is None or radius is None or event.get("level") not in USABLE_LEVELS:
            continue
        start = pd.Timestamp(event["date_start"]) - pd.Timedelta(days=window_days)
        end = pd.Timestamp(event["date_end"]) + pd.Timedelta(days=window_days)
        in_time = (dates >= start) & (dates <= end)
        nearby = firms[in_time]
        if len(nearby):
            nearby = nearby[haversine_km(event["lat"], event["lon"], nearby["latitude"].values, nearby["longitude"].values) <= radius]
        row = {
            "event_id": event["id"],
            "level": event["level"],
            "precision": event["location_precision"],
            "radius_km": radius,
            "points": len(nearby),
            "detected": len(nearby) > 0,
        }
        for col in rule_cols:
            row[f"{col}_points"] = int(nearby[col].astype(bool).sum()) if len(nearby) else 0
            row[f"{col}_detected"] = row[f"{col}_points"] > 0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--firms", required=True, type=Path, help="CSV có latitude, longitude, acq_date")
    parser.add_argument("--events", default=DEFAULT_EVENTS, type=Path)
    parser.add_argument("--rule-cols", nargs="*", default=[], help="Cột 0/1 đánh dấu điểm được mỗi quy tắc giữ lại")
    parser.add_argument("--window-days", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "event_match.csv")
    args = parser.parse_args()

    events = json.loads(args.events.read_text(encoding="utf-8"))["events"]
    firms = pd.read_csv(args.firms)
    result = match_events(events, firms, args.window_days, tuple(args.rule_cols))
    if result.empty:
        raise SystemExit("Không có vụ nào đủ điều kiện. Chạy scripts/geocode_fire_events.py trước.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False))
    print(f"\nVụ có điểm nhiệt: {int(result['detected'].sum())}/{len(result)}")
    for col in args.rule_cols:
        print(f"Vụ còn điểm nhiệt sau quy tắc {col}: {int(result[f'{col}_detected'].sum())}/{len(result)}")


if __name__ == "__main__":
    main()
