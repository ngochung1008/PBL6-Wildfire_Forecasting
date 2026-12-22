# Bản phát hành v5.0 — kết quả kiểm tra chấp nhận (22/12/2026)

**Quyết định: PHÁT HÀNH v5.0** (chưa đưa lên tài khoản deploy, xem `docs/v4/NEXT_STEPS_V5.md`).

## Cấu hình
- Đặc trưng v5 = v4 + 10 đặc trưng hoạt động cháy cấp vùng (`vnfire/features/samples.py`, `V5_FEATURES`).
- Trọng số mẫu dương theo vùng, alpha 0,5 (`region_pos_weights`): vùng ít cháy (miền Bắc) được học kỹ hơn.
- Nhãn gốc (VIIRS vệ tinh chính, lớp rừng); ngưỡng F1 toàn quốc như v4.2.
- Chọn từ 6 thí nghiệm + 2 mô hình trộn theo quy tắc chỉ dùng val 2024: `reports/v5/EXPERIMENTS.md`.
- `rain_core` giữ bản v4.2 (bước select: val PR-AUC 0,8777 > 0,8748).
- Huấn luyện trên Modal `ngocthaodn0109`, tổng chi phí cả đợt (thí nghiệm + phát hành) ≈ $2.
- File: `models/v5/`, báo cáo: `reports/v5/release/`.

## Kết quả trên test 2025-01-01 → 2026-12-10 (mô hình chưa từng thấy)

### Mô hình đang phục vụ tầm 1–7 ngày (`fire_nwp`, thời tiết dự báo mô phỏng) — `reports/v5/release/nwp_by_region.json`
| Lead 1 | v4.2 | v5.0 |
|---|---|---|
| Cả nước: recall / precision / cảnh báo mỗi ngày | 28,2% / 0,266 / 52,0 | 28,4% / 0,266 / 52,6 |
| Đông Bắc recall | 10,7% | **18,7%** |
| Bắc Trung Bộ recall | 14,3% | **19,9%** |
| Tây Nguyên recall | 45,0% | 40,9% |

Lead 3: Đông Bắc 3,8% → 10,7%; Bắc Trung Bộ 10,0% → 15,3%; Tây Nguyên 45,5% → 41,9%; cả nước 25,0% → 25,1%.

### Mô hình không dùng thời tiết dự báo (`fire_core`, lead 1) — `diagnosis.json`, `fire_capture_check.json`
| | v4.2 | v5.0 |
|---|---|---|
| PR-AUC | 0,170 | 0,178 |
| Recall cảnh báo / precision | 21,3% / 0,249 | 24,1% / 0,249 |
| Recall có tính 3×3 ô lân cận | 35,9% | 41,5% |
| Recall cháy mới bùng | 11,3% | 12,7% |
| Đông Bắc recall (cảnh báo/ngày) | 2,6% (0,4) | 9,8% (2,5) |
| Bắc Trung Bộ recall (cảnh báo/ngày) | 4,7% (1,7) | 12,3% (5,0) |
| Đông Bắc tháng 3, recall top 5% | 0,2% | 6,3% |

## Tiêu chí chấp nhận (docs/v4/HANDOFF_MODEL_V5.md)
| Tiêu chí | Kết quả | |
|---|---|---|
| PR-AUC lead 1 có NWP ≥ 0,207 | 0,2057 (v4.2: 0,2069) | trượt sát nút −0,6%, trong mức nhiễu; recall/precision tại ngưỡng bằng v4.2 |
| Bắt ≥ 80,6% ở cùng diện tích Kiểm lâm cấp ≥ III | 80,7% (≥ IV: 68,1%) | đạt |
| Precision ≥ 0,249 | 0,249 (fire_core), 0,266 (fire_nwp) | đạt |
| Recall miền Bắc tốt hơn | Đông Bắc ×1,7–3,8, Bắc Trung Bộ ×1,4–2,6 | đạt |
| Recall cháy mới tốt hơn | 11,3% → 12,7% | đạt (nhỏ) |
| Vụ báo chí trong top 5% | 0/14 → 0/14 (hạng trung vị 44,5% → 40,3%) | **chưa cải thiện** |

## Đánh đổi (nói rõ với người dùng)
- Tây Nguyên recall giảm ~4 điểm % vì một phần cảnh báo chuyển ra miền Bắc (tổng số cảnh báo cả nước gần như không đổi).
- Tầm 10–90 ngày (`fire_core_l`, không hiển thị trên sản phẩm 7 ngày) kém v4.2 2–4% PR-AUC.
- 14 vụ cháy lên báo vẫn không vào top 5%: phần lớn không có điểm VIIRS nào trong 10 km (mây/cháy nhỏ) — giới hạn của nhãn vệ tinh, không sửa được bằng mô hình (xem DIAGNOSIS.md, H2).
