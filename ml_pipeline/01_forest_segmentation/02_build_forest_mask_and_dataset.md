---
tags: [pbl6, wildfire, stage-01, dataset, v2-production]
step: 02
---

# Bước 2: Mặt nạ rừng & Dataset nhiên liệu (v2 Production)

> [!warning] Dữ liệu synthetic ≠ dữ liệu thương mại
> `--source offline` (và nhánh fallback của `auto`) **sinh ảnh giả từ chính nhãn WorldCover/Hansen** → mô hình chỉ học lại nhãn, IoU/Recall cao là **vô nghĩa**. Chỉ `source = sentinel2_l2a_stac` (ảnh Sentinel-2 L2A thật) mới cho số liệu hợp lệ. Mỗi patch ghi `source` trong manifest; Bước 3 tự gắn cờ `commercial_valid`.

## Thay đổi so với v1
| Hạng mục | v1 | v2 |
| :--- | :--- | :--- |
| Số patch | 90 | **≥ 450**: mỗi ô `is_forest_eligible` 1 patch (tâm ô) + patch phụ lệch tâm ở các ô `grass_30_ratio + shrub_20_ratio` cao nhất, chia tỷ lệ theo vùng sinh thái |
| Đầu vào | 6 kênh | **9 kênh** `[B02,B03,B04,B08,B11,B12,NDVI,NDMI,NBR]` (chỉ số chuẩn hóa `(x+1)/2`) |
| Nhãn | nhị phân | **3 lớp** (gộp Shrub 20 + Grass 30 vì Shrub chỉ ~0.0002) |
| Lọc mây | — | `SCL ∈ {0,3,8,9,10}` → nhãn `255` (bỏ khỏi loss/metric) |
| Lưu trữ | `.npz` float32 | `.npz` float16 tại `processed/patches_v2/`, manifest `sentinel2_worldcover_manifest_v2.parquet` (v1 giữ nguyên) |

## Nhãn 3 lớp
`0` Non-burnable (`40,50,60,80,95`, rừng mất sau 2021) · `1` Dense Forest (`WC=10` và `lossyear < 22`) · `2` Surface Fuel (`20`+`30`) · `255` NoData/mây. Patch 4 lớp cũ được gộp `3→2` khi nạp.

## Công thức
$\text{NDVI}=\frac{B08-B04}{B08+B04}$, $\text{NDMI}=\frac{B08-B11}{B08+B11}$, $\text{NBR}=\frac{B08-B12}{B08+B12}$. Hồi quy phản xạ STAC: trừ offset `1000` khi `s2:processing_baseline ≥ 04.00`, chia `10000`.

## Chống rò rỉ & nguồn ảnh
- Chia 70/15/15 theo `grid_id` (patch phụ cùng ô luôn cùng split), phân tầng theo vùng.
- `--source stac`: Earth Search, cảnh ít mây nhất (mùa khô 2024-11 → 2025-04, mây ≤ 20%). `auto`: 3 lần lỗi mạng liên tiếp → chuyển offline.
- Có cả ô vùng `other` (ngoài 5 bbox) vì vẫn là ô rừng đủ điều kiện.

## Chạy
```powershell
python ml_pipeline/01_forest_segmentation/02_build_forest_mask_and_dataset.py --source stac   # ảnh thật (cần mạng, vài chục phút)
python ml_pipeline/01_forest_segmentation/02_build_forest_mask_and_dataset.py --source offline # chỉ test pipeline
```
