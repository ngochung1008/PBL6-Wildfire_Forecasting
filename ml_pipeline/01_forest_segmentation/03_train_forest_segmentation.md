---
tags: [pbl6, wildfire, stage-01, training, v2-production]
step: 03
---

# Bước 3: Huấn luyện & hiệu chỉnh (v2 Production)

## Kiến trúc
- `auto` → **SegFormer-B2** (`smp.Segformer("mit_b2")`); `unetpp-resnet34` → `smp.UnetPlusPlus`; thiếu `segmentation_models_pytorch` (Windows local) → U-Net ResNet34 thuần torchvision.
- Đầu vào 9 kênh, đầu ra 3 lớp (softmax). Conv đầu: kênh `B02,B03,B04` nhận trọng số ImageNet (B,G,R), 6 kênh còn lại = trung bình × 0.3.
- Pretrain RGB (`RGBPretrainDataset`): DeepGlobe (pixel: forest→1, rangeland→3) + EuroSAT (nhãn yếu theo ảnh: Forest→1, Herbaceous/Pasture→3), RGB đặt vào 3 kênh đầu, 6 kênh còn lại = 0.

## Loss
$\mathcal{L}=(1-w)\,\text{Focal}_{\gamma=2}(\text{class\_weight}) + w\,(1-\text{Dice}_{\text{đa lớp}})$, $w=0.5$, `CLASS_WEIGHTS=(1.0, 2.0, 3.0)` cho `non_burnable/dense_forest/surface_fuel`; pixel `255` bị loại.

## Đánh giá & hiệu chỉnh
1. **Per-class** IoU/Precision/Recall + `miou` + `fuel_argmax` (gộp lớp 1–3 vs lớp 0) và **per-ecoregion** (`test_by_ecoregion`).
2. **Temperature Scaling**: tối ưu `T` bằng LBFGS (NLL) trên Val; báo `ece_before` → `ece_after` trên Test. `T` lưu trong checkpoint — nhân logits `/T` trước softmax khi xuất cho `05_multimodal_fusion`.
3. **Fuel gate**: `P(fuel)=P1+P2`, áp dụng vào quyết định lớp (gated mIoU + Recall nhất quán); ngưỡng chọn trên Val để Recall ≥ 0.92 (tối đa 0.5); `test_fuel_gate` báo IoU/Precision/Recall thực trên Test. `targets_met` = gated mIoU ≥ 0.85 **và** fuel Recall ≥ 0.92.

> [!warning] Đọc đúng kết quả
> `commercial_valid = true` chỉ khi `modal-prod` **và** 0 patch `synthetic_offline`. `local-test` chỉ kiểm tra pipeline chạy (1 epoch, ≤48 patch). Checkpoint v2 (3 lớp) **không tương thích** `ForestSegmentationInference` cũ (nhị phân); `model_registry.yaml` mục `forest_seg.artifacts` giữ nguyên, bản mới nằm ở `forest_seg.production`.

## Chế độ
| Mode | Epoch | Đầu ra |
| :--- | :--- | :--- |
| `local-test` | 1 | `models/forest_seg/local_fuel_ckpt.pt`, `local_fuel_metrics.json` |
| `modal-prod` | 30 (T4) | `models/forest_seg/forest_segformer_prod.pt`, `metrics_prod.json` |

Modal đóng gói `ml_pipeline/`, `processed/` (patch v2) và tập con RGB (400 ảnh DeepGlobe + 400 EuroSAT) để pretrain.

## Modal-prod: tải STAC trên cloud
`modal-prod` dùng Volume `wildfire-forest-seg-data`: nếu chưa đủ ≥450 patch STAC thật, container tự tải raster nhãn (WorldCover + Hansen lossyear) và patch Sentinel-2 (song song, resume được), lưu lại Volume; lần sau bỏ qua bước tải. Patch/manifest synthetic local KHÔNG được đóng gói vào image.

## Suy luận 3 lớp
`ForestFuelInference.from_checkpoint(...)`: `predict_proba` (P0,P1,P2 đã chia T), `predict_fuel_prob` (=P1+P2), `predict_grid_features` (`forest_ratio`, `surface_fuel_ratio`, `fuel_ratio`, `fuel_prob_mean`) cho `05_multimodal_fusion`. `ForestSegmentationInference` nhị phân cũ giữ nguyên.
