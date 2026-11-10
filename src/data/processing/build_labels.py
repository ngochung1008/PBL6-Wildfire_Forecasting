"""Gán nhãn ô-ngày cho bài toán dự báo cháy rừng ngày mai.

Dòng (grid_id, date) ứng với dự báo phát lúc 16:00 giờ Việt Nam ngày `date`, cho khoảng 16:00 ngày `date`
đến 16:00 ngày hôm sau. MODIS ghi theo ngày UTC: hai lượt bay ban ngày (khoảng 10:30 và 13:30 giờ Việt Nam)
của ngày UTC d+1 nằm trọn trong khoảng dự báo, nên nhãn lấy điểm cháy của ngày d+1.

Nhãn chính `label` (MODIS MOD14A1 + MYD14A1):
    điểm cháy trong lãnh thổ Việt Nam, che phủ cây Hansen năm 2000 từ 30%, độ tin cậy vừa hoặc cao (lớp 8, 9).
    NaN nếu ngày d+1 không có đủ cả Terra và Aqua, để mọi nhãn được đo cùng một cách.

Nhãn phụ, chỉ dùng khi so sánh hoặc hỗ trợ train, không thay nhãn chính:
    label_gfa        Global Fire Atlas: đám cháy rừng bắt đầu ngày d+1
    label_lowconf    MODIS cùng điều kiện nhưng chỉ có điểm độ tin cậy thấp (lớp 7)
    label_nonforest  MODIS độ tin cậy 8, 9 trong Việt Nam nhưng che phủ cây dưới 30% (thường là đốt đồng)
    n_pixels, frp_max  số điểm cháy và công suất bức xạ lớn nhất của nhãn chính

    python -m src.preprocessing.build_labels
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    GFA_IGNITIONS_PATH,
    GRID_GEOJSON_PATH,
    LABELS_PATH,
    MODIS_FIRE_PIXELS_PATH,
    MODIS_FIRE_RAW_DIR,
)

FIRE_ITEMS = MODIS_FIRE_RAW_DIR / "items.json"
OUT_PATH = LABELS_PATH
START, END = "2021-01-01", "2025-12-31"
FOREST_COVER = 30
CONFIDENT = (8, 9)


def satellite_days() -> dict[str, set[str]]:
    """Ngày có dữ liệu theo vệ tinh, suy từ danh sách file nguồn (mỗi file 8 ngày, không vượt qua năm)."""
    covered: dict[str, set[str]] = {"MOD": set(), "MYD": set()}
    for item in json.loads(FIRE_ITEMS.read_text(encoding="utf-8")):
        product, stamp = item.split(".")[:2]
        first = date(int(stamp[1:5]), 1, 1) + timedelta(days=int(stamp[5:]) - 1)
        for offset in range(8):
            day = first + timedelta(days=offset)
            if day.year == first.year:
                covered[product[:3]].add(day.isoformat())
    return covered


def pixel_groups(pixels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    inside = pixels[pixels["in_vietnam"] & pixels["grid_id"].notna()]
    forest = inside["tree_cover_2000"] >= FOREST_COVER
    confident = inside["fire_class"].isin(CONFIDENT)
    return {
        "main": inside[forest & confident],
        "lowconf": inside[forest & (inside["fire_class"] == 7)],
        "nonforest": inside[~forest & confident],
    }


def fire_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Một dòng cho mỗi ô và ngày UTC có cháy."""
    return frame.groupby(["grid_id", "date"]).agg(n_pixels=("frp_mw", "size"), frp_max=("frp_mw", "max")).reset_index()


def build() -> pd.DataFrame:
    grid = json.loads(GRID_GEOJSON_PATH.read_text(encoding="utf-8"))
    grid_ids = sorted(feature["properties"]["grid_id"] for feature in grid["features"])
    issue_days = pd.date_range(START, END)
    table = pd.MultiIndex.from_product([grid_ids, issue_days.strftime("%Y-%m-%d")], names=["grid_id", "date"]).to_frame(index=False)
    table["target_day"] = (pd.to_datetime(table["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

    covered = satellite_days()
    both = covered["MOD"] & covered["MYD"]
    table["n_satellites"] = table["target_day"].map(lambda d: (d in covered["MOD"]) + (d in covered["MYD"])).astype(np.int8)

    groups = pixel_groups(pd.read_parquet(MODIS_FIRE_PIXELS_PATH))
    main = fire_days(groups["main"]).rename(columns={"date": "target_day"})
    table = table.merge(main, on=["grid_id", "target_day"], how="left")
    table["n_pixels"] = table["n_pixels"].fillna(0).astype(np.int16)
    table["label"] = (table["n_pixels"] > 0).astype(np.float32)
    table.loc[~table["target_day"].isin(both), ["label", "n_pixels", "frp_max"]] = np.nan

    for name in ("lowconf", "nonforest"):
        days = fire_days(groups[name])[["grid_id", "date"]].rename(columns={"date": "target_day"}).assign(**{f"label_{name}": 1.0})
        table = table.merge(days, on=["grid_id", "target_day"], how="left")
        table[f"label_{name}"] = table[f"label_{name}"].fillna(0.0).where(table["target_day"].isin(both))
    # Chỉ có điểm độ tin cậy thấp: đã có nhãn chính thì không tính
    table["label_lowconf"] = table["label_lowconf"].where(table["label"] != 1, 0.0)

    gfa = pd.read_parquet(GFA_IGNITIONS_PATH)
    gfa = gfa[gfa["in_forest_grid"] & gfa["forest_fire"]]
    gfa_days = gfa.assign(target_day=gfa["start_date"].dt.strftime("%Y-%m-%d"))[["grid_id", "target_day"]].drop_duplicates()
    table = table.merge(gfa_days.assign(label_gfa=1.0), on=["grid_id", "target_day"], how="left")
    table["label_gfa"] = table["label_gfa"].fillna(0.0)
    return table.drop(columns="target_day").sort_values(["date", "grid_id"], ignore_index=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    table = build()
    table.to_parquet(OUT_PATH, index=False)
    labelled = table[table["label"].notna()]
    print(f"Đã ghi {OUT_PATH}: {len(table):,} dòng, {len(labelled):,} dòng có nhãn")
    summary = labelled.groupby(labelled["date"].str[:4]).agg(
        rows=("label", "size"), label=("label", "mean"), gfa=("label_gfa", "mean"), lowconf=("label_lowconf", "mean"), nonforest=("label_nonforest", "mean")
    )
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
