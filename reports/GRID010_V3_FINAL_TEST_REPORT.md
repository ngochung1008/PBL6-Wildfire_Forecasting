# LƯỚI 0,1° — v3: DỮ LIỆU NWP MỚI, NGƯỠNG THEO VÙNG VÀ LẦN CHẤM DUY NHẤT TRÊN TEST THẬT

Thứ tự cố định (đặt trước): (1) chọn dữ liệu trên fold A/B → (2) chọn cách đặt ngưỡng trên fold A/B → ghi quyết định ra đĩa → (3) mới đọc Test thật cho mô hình đã chọn → (4) kiểm lại bằng dự báo thật trên 64 ô.

## 1. Chọn dữ liệu: v3 (sai số 64 ô + dự báo bức xạ) so với v2 (sai số 16 ô)

Quy tắc: chọn v3 nếu CI ΔTP > 0 ở ≥ 2 khung và không khung nào kém có ý nghĩa.

| Khung | PR-AUC v2 (2023 / 2024) | PR-AUC v3 (2023 / 2024) | ΔTP v3 − v2 [CI 95%] | ΔPR-AUC |
|---|---|---|---|---|
| 24h | 0.2835 / 0.2512 | 0.2895 / 0.2551 | +217 [+77, +358] | +0.0047 [+0.0025, +0.0069] |
| 48h | 0.3715 / 0.3531 | 0.3813 / 0.3575 | +598 [+361, +812] | +0.0071 [+0.0054, +0.0090] |
| 72h | 0.4243 / 0.4144 | 0.4355 / 0.4200 | +1066 [+768, +1366] | +0.0085 [+0.0068, +0.0104] |

**→ Chọn `WBNnR`.**

## 2. Cách đặt ngưỡng: toàn quốc (P1) so với theo vùng (P2), gộp 2023 + 2024

Quy tắc: chọn P2 nếu recall miền Bắc tăng ≥ 0,05 và F1 giảm ≤ 0,01 ở cả 3 khung.

| Khung | Cách | Cảnh báo/ngày | Precision | Recall | F1 | Recall cháy mới | Recall miền Bắc |
|---|---|---|---|---|---|---|---|
| 24h | P1 | 81.2 | 0.272 | 0.398 | 0.323 | 0.214 | 0.456 |
| 24h | P2 | 96.3 | 0.243 | 0.422 | 0.308 | 0.239 | 0.447 |
| 48h | P1 | 136.3 | 0.342 | 0.467 | 0.395 | 0.327 | 0.499 |
| 48h | P2 | 154.1 | 0.318 | 0.49 | 0.386 | 0.352 | 0.505 |
| 72h | P1 | 191.7 | 0.376 | 0.515 | 0.434 | 0.4 | 0.539 |
| 72h | P2 | 206.3 | 0.355 | 0.523 | 0.423 | 0.41 | 0.52 |

**→ Chọn `P1`.**

## 3. Test thật 2025-01-01 → 2026-12-10 (chấm một lần)

Mô hình `WBNnR` train 2012-03 → 2023, dừng sớm và đặt ngưỡng trên 2024. NWP mô phỏng (ERA5 + sai số thật) cho cả 2.793 ô.

| Khung | Tỉ lệ cháy | PR-AUC [CI 95%] | Lift | PR cháy mới | PR miền Bắc | Cảnh báo/ngày · km² | Precision | Recall | F1 | Recall mới | Recall Bắc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24h | 1.76% | **0.229** [0.215, 0.243] | 13.0× | 0.129 | 0.242 | 49.5 · 6,090 | 0.284 | 0.286 | 0.285 | 0.14 | 0.333 |
| 48h | 3.22% | **0.316** [0.301, 0.330] | 9.8× | 0.216 | 0.316 | 107.1 · 13,171 | 0.33 | 0.393 | 0.359 | 0.27 | 0.424 |
| 72h | 4.55% | **0.372** [0.355, 0.387] | 8.2× | 0.278 | 0.363 | 156.9 · 19,296 | 0.364 | 0.449 | 0.402 | 0.346 | 0.471 |

### So với 0,25° cũ trên CÙNG giai đoạn Test (ngày phát hành 2025-07-01 → 2026-11-13)

| Khung | Mô hình | Tỉ lệ cháy | PR-AUC | Lift | PR cháy mới | Cảnh báo/ngày | km²/ngày | Precision | Recall |
|---|---|---|---|---|---|---|---|---|---|
| 24h | 0,25° M1_v5 | 5.68% | 0.476 | 8.4× | 0.215 | 31.6 | 24,320 | 0.415 | 0.519 |
| 24h | **0,1° WBNnR** | 1.53% | 0.220 | 14.4× | 0.120 | 38.9 | 4,779 | 0.289 | 0.263 |
| 48h | 0,25° M1_v5 | 9.38% | 0.557 | 5.9× | 0.326 | 55.3 | 42,573 | 0.454 | 0.601 |
| 48h | **0,1° WBNnR** | 2.82% | 0.307 | 10.9× | 0.200 | 88.7 | 10,907 | 0.332 | 0.373 |
| 72h | 0,25° M1_v5 | 12.44% | 0.598 | 4.8× | 0.393 | 68.6 | 52,844 | 0.495 | 0.613 |
| 72h | **0,1° WBNnR** | 4.00% | 0.364 | 9.1× | 0.259 | 130.6 | 16,065 | 0.366 | 0.428 |

### Tiêu chí bàn giao của gói vnfire (24h = lead 1, cùng định nghĩa nhãn)

| Tiêu chí | Ngưỡng | v3 |
|---|---|---|
| PR-AUC lead 1 có NWP (Test) | ≥ 0,207 | 0.229 ✅ |
| Precision ở ngưỡng vận hành | ≥ 0,249 | 0.284 ✅ |

### Theo vùng (Test, khung 24h)

| Vùng | Ô-ngày cháy | PR-AUC | Recall |
|---|---|---|---|
| Tây Bắc | 4,652 | 0.354 | 0.471 |
| Đông Bắc | 4,608 | 0.206 | 0.311 |
| ĐB sông Hồng | 167 | 0.050 | 0.138 |
| Bắc Trung Bộ | 5,307 | 0.172 | 0.237 |
| Nam Trung Bộ | 7,328 | 0.222 | 0.195 |
| Tây Nguyên | 7,461 | 0.280 | 0.361 |
| Đông Nam Bộ | 1,496 | 0.044 | 0.004 |
| ĐBSCL | 819 | 0.070 | 0.078 |

## 4. Kiểm lại bằng dự báo THẬT (lưu trữ Open-Meteo, 64 ô, Test)

| Khung | Ô-ngày | Ô-ngày cháy | PR-AUC NWP mô phỏng | PR-AUC NWP thật | Precision · Recall (mô phỏng) | Precision · Recall (thật) | Tương quan |
|---|---|---|---|---|---|---|---|
| 24h | 41,392 | 1,424 | 0.302 | **0.301** | 0.309 · 0.388 | 0.313 · 0.39 | 0.969 |
| 48h | 40,880 | 2,513 | 0.411 | **0.411** | 0.358 · 0.511 | 0.363 · 0.51 | 0.963 |
| 72h | 40,496 | 3,440 | 0.476 | **0.474** | 0.395 · 0.572 | 0.397 · 0.569 | 0.958 |


### So với 0,25° ở CÙNG diện tích tuần tra mỗi ngày (giai đoạn 2025-07-01 → 2026-11-13)

Mỗi ngày, 0,1° lấy số ô cao điểm nhất sao cho diện tích bằng diện tích cảnh báo của 0,25° (198 / 346 / 430 ô 0,1°).

| Khung | Diện tích/ngày | Recall 0,25° | **Recall 0,1°** | Precision 0,25° (ô 770 km²) | Precision 0,1° (ô 123 km²) |
|---|---|---|---|---|---|
| 24h | 24.320 km² | 0,519 | **0,492** | 0,415 | 0,106 |
| 48h | 42.573 km² | 0,601 | **0,603** | 0,454 | 0,138 |
| 72h | 52.844 km² | 0,613 | **0,641** | 0,495 | 0,167 |

Precision không so thẳng được, vì nó tính theo ô và một ô 0,25° bằng 6,25 ô 0,1°.

## Kết luận (viết tay, 22/12/2026)

1. **Dữ liệu v3 được chọn, và thắng ở cả 3 khung trên 2023/2024:** +217 / +598 / +1.066 ô đúng. Dữ liệu v3 gồm dự báo bức xạ (đại diện cho mây buổi trưa và chiều) và sai số đo trên 64 ô thay cho 16 ô. Không phải tải thêm dữ liệu con người, vì 0,1° đã có đủ (WorldCover 10 m, đường, dân cư, mép rừng giáp đất trồng trọt, lịch âm).
2. **Ngưỡng theo vùng bị loại.** Nó tăng số cảnh báo thêm 8–19% nhưng F1 giảm và recall miền Bắc không tăng, vì trọng số vùng lúc train đã xử lý phần này. Giữ ngưỡng F1 toàn quốc.
3. **Test thật (chấm một lần):** PR-AUC **0,229 / 0,316 / 0,372**, lift 13× / 9,8× / 8,2×. **Đạt cả 2 tiêu chí bàn giao của vnfire:** PR-AUC lead 1 là 0,229, so với ngưỡng ≥ 0,207 (v5.0: 0,206); precision là 0,284, so với ngưỡng ≥ 0,249.
4. **Dự báo thật xác nhận NWP mô phỏng là đúng.** Trên 64 ô, PR-AUC với dự báo thật gần như bằng mô phỏng (24h: 0,301 so với 0,302; 48h: 0,411 so với 0,411; 72h: 0,474 so với 0,476), tương quan 0,96–0,97.
5. **Test thấp hơn 2023/2024** (24h: 0,229 so với 0,25–0,29). Lý do chính: 2025–2026 ít cháy hơn (tỉ lệ 1,76% so với 2,0%), và ngưỡng chọn trên 2024 sinh ra ít cảnh báo hơn trên Test (50 so với 80 ô/ngày). Vì vậy recall ở ngưỡng vận hành chỉ còn 0,29 / 0,39 / 0,45. Nếu cần recall cao hơn, có thể nới ngưỡng khi vận hành, theo mục tiêu số ô/ngày.
6. **So với 0,25° trên cùng giai đoạn:** lift gấp khoảng 1,7–1,9 lần (14,4× / 10,9× / 9,1× so với 8,4× / 5,9× / 4,8×). **Ở cùng diện tích tuần tra, 0,1° bắt được tỉ lệ vụ cháy ngang 0,25°** (0,49 / 0,60 / 0,64 so với 0,52 / 0,60 / 0,61), nhưng chỉ ra ô 123 km² thay vì 770 km². Ở ngưỡng F1 của riêng nó, 0,1° chỉ cảnh báo 20–30% diện tích của 0,25°.
7. **Điểm yếu còn lại:**
   - Đông Nam Bộ, ĐBSCL và ĐB sông Hồng: ít cháy rừng, PR-AUC chỉ 0,04–0,07, gần như không bắt được.
   - Cháy mới ở 24h: PR-AUC 0,13, recall 0,14.
