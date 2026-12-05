# Làm sạch & Hợp nhất Nhãn Cháy Rừng Việt Nam 2000–2026 (`clean_forest_fire_labels_2000_2026.md`)

## 1. Mục tiêu
Chắt lọc từ **~10.89 triệu điểm nhiệt thô** (MODIS `2000–2026` + VIIRS `2012–2026`) thành bộ nhãn **Cháy rừng sạch 100%** tại Việt Nam, loại bỏ hoàn toàn:
- Điểm nhiệt độ tin cậy thấp của cảm biến.
- Nguồn nhiệt công nghiệp cố định (xi măng, thép, lọc dầu, giàn khoan).
- Đốt rơm rạ/nương rẫy trên đất nông nghiệp & đô thị.
- Điểm cháy trên đất đã mất rừng từ các năm trước đó.

## 2. Quy trình 4 Bước Lọc Chéo
1. **Lọc cảm biến:** Loại `confidence == 'l'` (VIIRS) và `confidence < 30` (MODIS).
2. **Lọc công nghiệp & WorldCover 10m:** Loại bán kính nguồn nhiễu trong `configs/regions_vn.yaml` và lớp `40` (Cropland), `50` (Built-up) trên `ESA WorldCover 2021`.
3. **Xác thực biến động rừng năm $Y$ (Hansen GFC 2024):**
   $$\text{IsForest}(Y) = \big(\text{WC} \in \{10, 95\} \lor \text{TreeCover}_{2000} \ge 30\% \lor \text{Gain} = 1\big) \land \big(\text{LossYear} = 0 \lor 2000 + \text{LossYear} \ge Y\big)$$
4. **Hợp nhất đa nguồn không khuyết ngày:** `2000–2011` dùng MODIS; `2012–2026` dùng VIIRS 375m và tự động lấp ngày khuyết bằng MODIS (`MODIS_GAP_FILL`).
