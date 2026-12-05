# Nhánh 1: Nhận diện & Phân mảnh Rừng (`train_forest_seg.md`)

## 1. Mục tiêu bài toán
Tạo **Mặt nạ Rừng (Forest Mask)** ở độ phân giải 10m từ ảnh đa phổ Sentinel-2 (6 kênh: Red, Green, Blue, NIR, SWIR-1, SWIR-2) để loại bỏ hoàn toàn các điểm dị nhiệt giả trên đất nông nghiệp (đốt rơm rạ), khu công nghiệp và đô thị.

## 2. Kiến trúc Ensemble 2 Mô hình
- **Model A (`U-Net ResNet34`)**: Kiến trúc Encoder-Decoder với Skip Connections bảo toàn chi tiết biên rừng ở độ phân giải 10m.
- **Model B (`DeepLabV3+ / SegFormer MiT-B2`)**: Dùng Atrous Spatial Pyramid Pooling (ASPP) / Transformer attention để nắm bắt ngữ cảnh rộng, khẳng định chéo ranh giới rừng và chống nhiễu mây mỏng.
- **Khẳng định chéo**: $\text{ForestProb} = 0.5 \cdot P_{\text{UNet}} + 0.5 \cdot P_{\text{DeepLab}}$.

## 3. Hàm mất mát (`MaskedDiceBCELoss`)
$$\mathcal{L} = 0.5 \cdot \text{BCE}_{\text{masked}}(y, \hat{p}) + 0.5 \cdot \left(1 - \frac{2\sum y\hat{p} + \epsilon}{\sum y + \sum \hat{p} + \epsilon}\right)$$
Mọi pixel mây/NoData có nhãn `255` đều bị loại khỏi gradient.

## 4. Siêu tham số & Đọc chỉ số đánh giá
- **Siêu tham số**: `epochs=18`, `batch_size=8`, `lr=3e-4` (AdamW + CosineAnnealingLR + Mixed Precision AMP).
- **Split chống rò rỉ không gian**: Chia train/val/test theo `grid_id` phân tầng theo 5 vùng sinh thái (`70% / 15% / 15%`).
- **Cách đọc chỉ số**:
  - **IoU (Intersection over Union)**: Mức độ trùng khớp giữa vùng rừng dự đoán và nhãn ESA WorldCover (`>= 0.80` là tốt).
  - **Dice Score (F1 Pixel)**: $\frac{2 \cdot \text{TP}}{2\text{TP} + \text{FP} + \text{FN}}$.
  - **Pixel Accuracy**: Tỷ lệ pixel đúng trên tập pixel hợp lệ (không tính mây).
