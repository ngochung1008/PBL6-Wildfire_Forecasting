"""Đối chiếu nhãn Global Fire Atlas với các vụ cháy trên báo.

Một vụ được xem là khớp nếu có đám cháy GFA gần vị trí, và thời gian cháy của đám đó giao với thời gian vụ
trong sai số vài ngày. Vì Việt Nam có rất nhiều đám cháy mùa khô, tỷ lệ khớp phải so với mức trùng hợp:
cùng vị trí và cùng ngày trong năm nhưng ở các năm khác.

    python scripts/validate_labels_with_events.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline.core.config.settings import EVENT_VALIDATION_PATH, FIRE_EVENTS_JSON_PATH, GFA_IGNITIONS_PATH
from ml_pipeline.scripts.match_fire_events import RADIUS_KM, USABLE_LEVELS, haversine_km

EVENTS = FIRE_EVENTS_JSON_PATH
IGNITIONS = GFA_IGNITIONS_PATH
OUT = EVENT_VALIDATION_PATH
TOLERANCE_DAYS = 3
LAST_GFA_DAY = pd.Timestamp("2026-02-28")


def matches(fires: pd.DataFrame, event: dict, radius: float, shift_years: int = 0) -> pd.DataFrame:
    start = pd.Timestamp(event["date_start"]) + pd.DateOffset(years=shift_years) - pd.Timedelta(days=TOLERANCE_DAYS)
    end = pd.Timestamp(event["date_end"]) + pd.DateOffset(years=shift_years) + pd.Timedelta(days=TOLERANCE_DAYS)
    in_time = fires[(fires["start_date"] <= end) & (fires["end_date"] >= start)]
    if in_time.empty:
        return in_time
    return in_time[haversine_km(event["lat"], event["lon"], in_time["lat"].to_numpy(), in_time["lon"].to_numpy()) <= radius]


def evaluate(events: list[dict], fires: pd.DataFrame) -> pd.DataFrame:
    rows = []
    forest = fires[fires["forest_fire"]]
    for event in events:
        radius = RADIUS_KM.get(event.get("location_precision") or "")
        usable = event.get("lat") is not None and radius is not None and event["level"] in USABLE_LEVELS
        covered = pd.Timestamp(event["date_end"]) <= LAST_GFA_DAY
        if not (usable and covered):
            continue
        found = matches(fires, event, radius)
        found_forest = matches(forest, event, radius)
        # Mức trùng hợp: cùng vị trí, cùng thời điểm trong năm, ở 5 năm khác trong giai đoạn có GFA
        year = pd.Timestamp(event["date_start"]).year
        shifts = [y - year for y in range(2010, 2021) if y != year][:5]
        control = np.mean([len(matches(forest, event, radius, shift)) > 0 for shift in shifts])
        area = event.get("area_ha_max") or event.get("area_ha_min")
        rows.append(
            {
                "id": event["id"],
                "date": event["date_start"],
                "province": event["province"],
                "precision": event["location_precision"],
                "radius_km": radius,
                "area_ha": area,
                "matched_any": len(found) > 0,
                "matched_forest": len(found_forest) > 0,
                "n_forest": len(found_forest),
                "control_rate": float(control),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    events = json.loads(EVENTS.read_text(encoding="utf-8"))["events"]
    fires = pd.read_parquet(IGNITIONS)
    result = evaluate(events, fires)
    result.to_parquet(OUT, index=False)
    print(result.drop(columns=["province"]).to_string(index=False))
    print(f"\nVụ đối chiếu được: {len(result)}/{len(events)}")
    print(f"Khớp mọi loại đất: {result['matched_any'].mean():.0%}, khớp nhãn rừng: {result['matched_forest'].mean():.0%}")
    print(f"Mức trùng hợp với nhãn rừng: {result['control_rate'].mean():.0%}")
    large = result[result["area_ha"].fillna(0) >= 25]
    print(f"Riêng vụ từ 25 ha ({len(large)} vụ): khớp {large['matched_forest'].mean():.0%}, trùng hợp {large['control_rate'].mean():.0%}")


if __name__ == "__main__":
    main()
