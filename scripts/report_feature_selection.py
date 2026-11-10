"""Dựng bộ dữ liệu cuối và báo cáo lọc feature từ kết quả của scripts/select_features.py.

    python scripts/report_feature_selection.py

Ghi:
    data/processed/dataset.parquet   ô-ngày 2021-01-31 đến 2025-12-31: feature đã chọn và các cột nhãn
    docs/FEATURE_SELECTION.md        báo cáo ngắn cho nhóm
    docs/feature_selection.html      báo cáo trực quan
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

from src.config import (
    DATASET_PATH,
    DOCS_DIR,
    FEATURE_SELECTION_DIR,
    FEATURES_CANDIDATES_PATH,
    LABELS_PATH,
)
from scripts.select_features import GROUP_OF, LABEL_VARIANTS

RESULT = FEATURE_SELECTION_DIR
TEMPLATE = ROOT / "scripts" / "feature_selection_template.html"
LABEL_COLUMNS = ["label", "label_train", "label_gfa", "label_lowconf", "label_nonforest", "n_pixels", "frp_max", "n_satellites"]

MEANING = {
    "t2m_max": "Nhiệt độ cao nhất 24h tới (°C)", "t2m_mean": "Nhiệt độ trung bình 24h tới", "t2m_min": "Nhiệt độ thấp nhất 24h tới",
    "t2m_range": "Biên độ nhiệt 24h tới (cao nhất trừ thấp nhất)", "rh_min": "Độ ẩm thấp nhất 24h tới (%)", "rh_mean": "Độ ẩm trung bình 24h tới",
    "vpd_max": "Độ khô không khí (VPD) cao nhất 24h tới", "vpd_mean": "Độ khô không khí (VPD) trung bình 24h tới", "wind_max": "Gió mạnh nhất 24h tới",
    "wind_mean": "Gió trung bình 24h tới", "u10_mean": "Gió hướng đông-tây trung bình", "v10_mean": "Gió hướng bắc-nam trung bình",
    "gust_max": "Gió giật mạnh nhất 24h tới", "rain_24h": "Mưa dự báo 24h tới", "soilw": "Độ ẩm đất lớp mặt", "tcdc_mean": "Mây che phủ trung bình",
    "dswrf": "Bức xạ mặt trời", "rain_3d": "Tổng mưa 3 ngày trước", "rain_7d": "Tổng mưa 7 ngày trước", "rain_14d": "Tổng mưa 14 ngày trước",
    "rain_30d": "Tổng mưa 30 ngày trước", "dry_days": "Số ngày liên tiếp không mưa", "t2m_max_7d": "Nhiệt độ cao nhất trung bình 7 ngày trước",
    "vpd_max_7d": "VPD cao nhất trung bình 7 ngày trước", "rh_min_7d": "Độ ẩm thấp nhất trung bình 7 ngày trước", "soilw_change_7d": "Độ ẩm đất thay đổi so với 7 ngày trước",
    "ffmc": "FFMC: độ khô lớp vật liệu cháy mỏng trên mặt", "dmc": "DMC: độ khô lớp mùn", "dc": "DC: độ khô lớp đất sâu, hạn dài",
    "isi": "ISI: tốc độ lan ban đầu", "bui": "BUI: lượng vật liệu cháy sẵn có", "fwi": "FWI: chỉ số nguy cơ cháy tổng hợp",
    "ndvi_forest": "Độ xanh rừng (NDVI) kỳ gần nhất", "evi_forest": "Độ xanh rừng (EVI) kỳ gần nhất", "ndvi_all": "Độ xanh cả ô (NDVI)",
    "ndvi_change": "NDVI rừng thay đổi so với 16 ngày trước", "ndvi_age": "Số ngày từ kỳ NDVI gần nhất", "oni": "Chỉ số El Niño/La Niña (ONI)",
    "gfa_climatology": "Tần suất cháy rừng của ô theo tháng, 2003-2020", "fire_prev_1d": "Có cháy rừng hôm qua", "fire_prev_7d": "Số ngày có cháy rừng trong 7 ngày trước",
    "fire_prev_30d": "Số ngày có cháy rừng trong 30 ngày trước", "nonforest_fire_prev_7d": "Số ngày có đốt ngoài rừng trong 7 ngày trước",
    "days_since_fire": "Số ngày từ lần cháy rừng gần nhất (tối đa 60)", "sin_doy": "Mùa trong năm (sin)", "cos_doy": "Mùa trong năm (cos)",
    "lat_center": "Vĩ độ tâm ô", "lon_center": "Kinh độ tâm ô", "elevation_mean": "Độ cao trung bình", "elevation_std": "Độ gồ ghề địa hình",
    "slope_mean": "Độ dốc trung bình", "tree_ratio": "Tỷ lệ cây gỗ (WorldCover)", "shrub_ratio": "Tỷ lệ cây bụi", "grass_ratio": "Tỷ lệ cỏ",
    "crop_ratio": "Tỷ lệ đất nông nghiệp", "urban_ratio": "Tỷ lệ đô thị", "bare_ratio": "Tỷ lệ đất trống", "water_ratio": "Tỷ lệ mặt nước",
    "wetland_ratio": "Tỷ lệ đất ngập nước", "mangrove_ratio": "Tỷ lệ rừng ngập mặn", "tree_cover_mean": "Che phủ cây trung bình (Hansen)",
    "forest30_ratio": "Tỷ lệ rừng che phủ từ 30%", "forest_loss_ratio_2001_2020": "Tỷ lệ mất rừng 2001-2020", "forest_loss_ratio_2016_2020": "Tỷ lệ mất rừng 2016-2020",
    "vietnam_fraction": "Phần ô nằm trong Việt Nam", "population_density": "Mật độ dân số", "road_density": "Mật độ đường",
}

TIMING = [
    ("Dự báo GFS", "Run 00 UTC ngày d, khoảng 16:00 ngày d đến 16:00 ngày d+1", "Có từ khoảng 12:00 ngày d"),
    ("Tích lũy, FWI", "Chuỗi dự báo của các ngày phát trước d", "FWI để trống đến khi ổn định (DC 223 ngày)"),
    ("NDVI, EVI", "Kỳ 16 ngày kết thúc ngày e dùng từ e+8", "Cùng một độ trễ cho mọi năm"),
    ("ONI", "Tháng M-1 nếu đã qua ngày 10, nếu chưa thì M-2", ""),
    ("Lịch sử cháy", "MODIS đến hết ngày UTC d-1 (07:00 ngày d)", "Kiểm tra: fire_prev_1d khớp 100% với nhãn ngày d-2"),
    ("Khí hậu cháy, lớp tĩnh", "GFA 2003-2020, WorldCover, DEM, Hansen, dân số", "Trước toàn bộ giai đoạn dữ liệu"),
    ("Nhãn", "MODIS ngày UTC d+1, hai lượt bay ban ngày nằm trong khoảng dự báo", "Bỏ ngày thiếu Terra hoặc Aqua"),
]


def build_dataset(selected: list[str], train_variant: str) -> pd.DataFrame:
    features = pd.read_parquet(FEATURES_CANDIDATES_PATH, columns=["grid_id", "date", *selected])
    labels = pd.read_parquet(LABELS_PATH)
    target, mask = LABEL_VARIANTS[train_variant](labels)
    labels["label_train"] = np.where(mask, np.asarray(target, dtype=float), np.nan)
    labels.loc[labels["label"].isna(), "label_train"] = np.nan
    table = features.merge(labels, on=["grid_id", "date"], how="left")
    table = table[["grid_id", "date", *selected, *LABEL_COLUMNS]]
    table.to_parquet(DATASET_PATH, index=False)
    return table


def year_summary(table: pd.DataFrame) -> list[dict]:
    rows = []
    for year, part in table.groupby(table["date"].str[:4]):
        labelled = part[part["label"].notna()]
        rows.append({"year": year, "rows": len(part), "labelled": len(labelled), "label": float(labelled["label"].mean()), "label_train": float(labelled["label_train"].mean()), "gfa": float(labelled["label_gfa"].mean())})
    return rows


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%".replace(".", ",")


def num(value: float, digits: int = 3) -> str:
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def write_markdown(data: dict) -> None:
    s = data["summary"]
    chosen = data["chosen_step"]
    best = data["best_step"]
    lines = [
        "# Lọc feature và gán nhãn",
        "",
        "Kết quả trực quan: mở `docs/feature_selection.html`. Chạy lại: `python -m src.preprocessing.build_labels`, `python -m src.features.build_dataset`, "
        "`python scripts/select_features.py`, `python scripts/report_feature_selection.py`.",
        "",
        "## Kết quả",
        "",
        f"- **{s['n_candidates']} feature ứng viên → chọn {len(s['selected'])}.** PR-AUC {num(chosen['pr_auc'])}, bộ tốt nhất ({best['n_features']} feature) {num(best['pr_auc'])}, "
        f"đoán ngẫu nhiên {num(s['positive_rate'])}.",
        f"- **Nhãn chính:** MODIS, điểm cháy trong Việt Nam, che phủ cây từ 30%, độ tin cậy 8-9, cháy ngày d+1. Tỷ lệ dương 2021-2023: {pct(s['positive_rate'], 2)}.",
        f"- **Nhãn để train (`label_train`):** {data['train_variant']}. {data['variant_reason']}",
        "- Chỉ dùng 2021-2023, đánh giá leave-one-year-out (train 2 năm, đo năm còn lại). 2024 và 2025 chưa được nhìn tới.",
        "",
        "## Feature được chọn",
        "",
        "| Feature | Nhóm | Ý nghĩa | Đóng góp (giảm PR-AUC khi xáo trộn) |",
        "|---|---|---|---:|",
    ]
    for row in data["importance"]:
        lines.append(f"| `{row['feature']}` | {GROUP_OF[row['feature']]} | {MEANING[row['feature']]} | {num(row['importance'], 4)} |")
    lines += [
        "",
        "## Cách lọc",
        "",
        "| Bước | Quy tắc | Còn lại |",
        "|---|---|---:|",
        f"| 1. Chất lượng | Bỏ nếu thiếu trên 20% hoặc một giá trị chiếm trên 99% | {s['after_quality']} |",
        f"| 2. Từng feature | ROC-AUC riêng theo từng năm, dùng để xếp hạng | {s['after_quality']} |",
        f"| 3. Trùng thông tin | Cặp \\|Spearman\\| ≥ 0,9: giữ feature có ROC-AUC riêng cao hơn | {s['after_redundancy']} |",
        f"| 4. Loại dần bằng mô hình | Gradient boosting, mỗi vòng bỏ feature đóng góp ít nhất; chọn bộ nhỏ nhất kém bộ tốt nhất không quá 1 sai số chuẩn | {len(s['selected'])} |",
        "",
        "Bị bỏ vì trùng thông tin: " + ", ".join(f"`{r['dropped']}` (trùng `{r['kept']}`, {num(r['spearman_abs'], 2)})" for r in data["redundancy"]) + ".",
        "",
        "## Nhóm nào quan trọng",
        "",
        "PR-AUC giảm bao nhiêu khi bỏ cả nhóm khỏi bộ đã chọn (khoảng tin cậy 95%, bootstrap theo ngày):",
        "",
        "| Nhóm | Feature | Giảm PR-AUC | Khoảng tin cậy |",
        "|---|---|---:|---|",
    ]
    for row in data["groups"]:
        lines.append(f"| {row['group']} | {row['features']} | {num(-row['delta'])} | {num(-row['ci_high'])} đến {num(-row['ci_low'])} |")
    lines += [
        "",
        *data["group_notes"],
        "",
        "## Nhãn phụ",
        "",
        "Train bằng từng cách, đo trên nhãn chính. Chỉ nhận cách dùng nhãn phụ khi cận dưới khoảng tin cậy của mức tăng lớn hơn 0.",
        "",
        "| Cách train | Tỷ lệ dương | PR-AUC | Chênh so với nhãn chính | Cận dưới 95% |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in data["variants"]:
        lines.append(f"| {row['variant']} | {pct(row['train_positive_rate'], 2)} | {num(row['pr_auc'])} | {num(row['delta'], 4)} | {num(row['ci_low'], 4)} |")
    lines += [
        "",
        "## Đồng nhất thời gian",
        "",
        "Mọi feature của dòng ngày d đều có trước 16:00 ngày d, cùng quy tắc cho mọi năm.",
        "",
        "| Nguồn | Lấy dữ liệu | Ghi chú |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for a, b, c in TIMING],
        "",
        "## Bộ dữ liệu",
        "",
        f"`data/processed/dataset.parquet`: {thousands(data['dataset_rows'])} dòng ô-ngày, 460 ô, từ 2021-01-31 đến 2025-12-31.",
        "",
        "| Năm | Dòng | Có nhãn | Nhãn chính | label_train | GFA |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {r['year']} | {thousands(r['rows'])} | {thousands(r['labelled'])} | {pct(r['label'], 2)} | {pct(r['label_train'], 2)} | {pct(r['gfa'], 2)} |" for r in data["years"]],
        "",
        "Cột nhãn: `label` nhãn chính (NaN khi thiếu vệ tinh, bỏ khi train và đánh giá), `label_train` nhãn dùng để train, "
        "`label_gfa`, `label_lowconf`, `label_nonforest` nhãn phụ, `n_pixels`, `frp_max` số điểm cháy và công suất, `n_satellites`.",
        "",
        "## Cần lưu ý",
        "",
        "- Tháng 7 đến giữa 11/2025 không có dữ liệu MODIS: không có nhãn, lịch sử cháy và NDVI bị trống hoặc cũ. Khi chia test cần tính đến.",
        "- `lat_center`, `lon_center` cho mô hình nhớ vùng hay cháy. Nếu muốn mô hình dùng được cho vùng chưa có dữ liệu thì nên thử bỏ hai feature này.",
        "- `vietnam_fraction` có ích vì nhãn chỉ đếm điểm cháy trong Việt Nam: ô nằm một phần ngoài biên giới có ít nhãn hơn.",
        "- Nhãn MODIS vẫn chứa một phần đốt nương rẫy sát rừng, và bỏ sót cháy dưới mây.",
        "- Đánh giá luôn dùng `label`, kể cả khi train bằng `label_train`.",
        "- Bước tiếp theo: nhóm duyệt bộ feature và nhãn, rồi chia train, validation, test.",
        "",
    ]
    (ROOT / "docs" / "FEATURE_SELECTION.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    summary = json.loads((RESULT / "summary.json").read_text(encoding="utf-8"))
    steps = pd.read_csv(RESULT / "4_elimination.csv")
    variants = pd.read_csv(RESULT / "6_label_variants.csv")
    better = variants[variants["better"]].sort_values("delta", ascending=False)
    if better.empty:
        train_variant, reason = "Chỉ nhãn chính", "Không cách dùng nhãn phụ nào làm PR-AUC tăng rõ ràng, nên train bằng nhãn chính; nhãn phụ vẫn giữ trong bảng."
    else:
        top = better.iloc[0]
        train_variant = top["variant"]
        reason = f"Cách này tăng PR-AUC {num(top['delta'], 4)} (cận dưới 95% {num(top['ci_low'], 4)}) so với chỉ dùng nhãn chính."
    table = build_dataset(summary["selected"], train_variant)
    quality = pd.read_csv(RESULT / "1_quality.csv")
    groups = pd.read_csv(RESULT / "5_group_ablation.csv")
    unsure = groups[groups["ci_high"] >= 0]
    group_notes = []
    if not unsure.empty:
        names = ", ".join(f"{g} (`{f}`)" for g, f in zip(unsure["group"], unsure["features"]))
        group_notes = [
            f"Chưa chắc có ích: {names}. Khoảng tin cậy chạm 0, tức là bỏ đi chưa chắc làm mô hình kém hơn. Thuật toán vẫn giữ vì bộ 17 feature "
            "được chọn theo quy tắc đặt trước (bước 4); nhóm có thể thử bỏ khi train chính thức và so trên validation."
        ]
    uni = pd.read_csv(RESULT / "2_univariate.csv")
    data = {
        "summary": summary,
        "steps": steps.to_dict("records"),
        "chosen_step": steps[steps["chosen"]].iloc[0].to_dict(),
        "best_step": steps[steps["best"]].iloc[0].to_dict(),
        "importance": pd.read_csv(RESULT / "4_importance.csv").to_dict("records"),
        "redundancy": pd.read_csv(RESULT / "3_redundancy.csv").to_dict("records"),
        "groups": pd.read_csv(RESULT / "5_group_ablation.csv").to_dict("records"),
        "variants": variants.to_dict("records"),
        "train_variant": train_variant,
        "variant_reason": reason,
        "group_notes": group_notes,
        "years": year_summary(table),
        "dataset_rows": len(table),
        "timing": TIMING,
        "meaning": MEANING,
        "group_of": GROUP_OF,
        "candidates": [
            {"feature": r["feature"], "group": r["group"], "auc": float(uni.set_index("feature")["strength"].get(r["feature"], np.nan)),
             "status": "chọn" if r["feature"] in summary["selected"] else "trùng" if r["feature"] in {x["dropped"] for x in pd.read_csv(RESULT / "3_redundancy.csv").to_dict("records")} else "bỏ" if r["drop_reason"] else "loại dần"}
            for r in quality.to_dict("records")
        ],
    }
    write_markdown(data)
    payload = json.dumps(data, ensure_ascii=False, default=float).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", payload)
    (ROOT / "docs" / "feature_selection.html").write_text(html, encoding="utf-8")
    print(f"Đã ghi dataset.parquet ({len(table):,} dòng), docs/FEATURE_SELECTION.md, docs/feature_selection.html")


if __name__ == "__main__":
    main()
