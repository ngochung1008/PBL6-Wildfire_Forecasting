# GRID 0.1° — KẾ HOẠCH TRAIN v4 (bản viết lại, 23/12/2026)

*Bản này thay cho phần kế hoạch ở `GRID010_V4_IMPROVEMENT_PLAN.md`. Phân tích lỗi, kinh nghiệm cũ và tài liệu tham khảo vẫn giữ ở file đó.*

## 0. Mục tiêu

| # | Mục tiêu | Thước đo | Mốc v3 (2023+2024, 24h / 72h) |
|---|---|---|---|
| 1 | **Mỗi vụ cháy mới phải có ít nhất 1 vùng cảnh báo phủ tới** | % vụ mới có cảnh báo trong 3×3 quanh nó, với 20 / 40 / 80 vùng chú ý mỗi ngày | 34 / 52 / 72% và 29 / 46 / 67% |
| 2 | Không làm kém đi phần điểm nóng | TP tại ngân sách FP; PR-AUC | PR-AUC 0,272 / 0,427 |
| 3 | Báo cáo trung thực | Tách số liệu cháy mới / đang cháy / theo vùng; ghi rõ phần nào là "bám theo lửa cũ" | Hiện v3 chỉ phủ 18% vụ mới, và 93% cảnh báo nằm ở vùng có lửa cũ |

**Vụ cháy mới:** nhóm ô liền nhau có cháy trong cửa sổ t0+1..t0+k, trong khi cả ô đó lẫn 8 ô quanh nó không có lửa VIIRS trong t0−6..t0. Trung bình có khoảng 8 vụ/ngày ở khung 24h và khoảng 21 vụ/ngày ở khung 72h.

## 1. Kiến trúc: hai tầng cảnh báo

```
          ┌──────────────────────────── Tầng A: ĐIỂM NÓNG (ô 0,1°) ─────────────────────────────┐
dữ liệu → │ LightGBM theo khung 24/48/72h (v3 = WBNnR) + đặc trưng mới → ngưỡng F1 quốc gia      │ → danh sách ô
          └──────────────────────────────────────────────────────────────────────────────────────┘
          ┌──────────────────────── Tầng B: VÙNG CHÚ Ý CHÁY MỚI (khối 3×3) ─────────────────────┐
dữ liệu → │ Mô hình riêng, chỉ train trên ô "sạch" → xếp hạng → chọn N vùng/ngày, không chồng nhau │ → N vùng 3×3
          └──────────────────────────────────────────────────────────────────────────────────────┘
```

**Vì sao cần tầng B riêng:**
- 93% cảnh báo hiện nay nằm ở vùng có lửa cũ. Mô hình chung bị nhóm "đang cháy / tái phát" lấn át.
- Ở ô sạch, PR-AUC chỉ đạt 0,04–0,08.
- Dù vậy, khi xếp hạng riêng trong các ô sạch, p của v3 vẫn tốt hơn ngẫu nhiên khoảng 2,7 lần, nghĩa là có tín hiệu để khai thác.

## 2. Tầng B — mô hình vùng chú ý cháy mới (ưu tiên 1)

**Dòng dữ liệu (row)**
- Mỗi dòng là một cặp (t0, ô trung tâm c) với khối 3×3 quanh c **sạch**, tức không có lửa trong t0−6..t0.
- Ước tính khoảng 1,5 triệu dòng mỗi năm, tức khoảng 16 triệu dòng cho giai đoạn 2012–2024.

**Nhãn**
- `y_block_k` = 1 nếu có ô nào trong 3×3 cháy trong t0+1..t0+k, với k = 1, 2, 3.
- Nhãn theo khối đúng với yêu cầu "ô lân cận yếu cũng được", và ít nhiễu vị trí hơn nhãn theo ô.

**Mẫu và trọng số**
- Lấy 15% số dòng âm, trọng số 1/rate (giống WBNn).
- Trọng số dương theo vùng với alpha 0,5, để Đông Nam Bộ và ĐBSCL không bị chìm.

**Đặc trưng**, theo từng nhóm để làm ablation:

| Nhóm | Nội dung | Nguồn | Có sẵn? |
|---|---|---|---|
| B-base | 153 đặc trưng v5 của ô trung tâm, NWP mô phỏng có bức xạ (như WBNnR) | cube hiện tại | ✅ |
| B-blk | Tổng hợp trên khối 3×3: mean/max của FWI, VPD, rain, `swvl1`, tỷ lệ rừng, nhiên liệu, đường, dân số, mép rừng–ruộng; số ô rừng trong khối | cube, static | ✅ (tính thêm) |
| B-dist | **Khoảng cách tới điểm cháy gần nhất** trong 1/3/7/30 ngày; số điểm VIIRS và điểm đốt nông nghiệp ở vòng 5×5 và 7×7 (ngoài khối); hướng của đám cháy gần nhất | `y_fire`, `aux_viirs_all` | ✅ (tính thêm) |
| B-hist | Lịch sử khối: số mùa có cháy trong ±15 ngày quanh ngày hiện tại (LOYO), ngày kể từ lần cháy cuối của khối, khoảng cách điển hình giữa các đợt | `y_fire` | ✅ (tính thêm) |
| B-wind | Gió dự báo theo hướng; đám cháy gần nhất có nằm **đầu gió** của khối không | ERA5-Land u10/v10 lúc 13h và 16h; Open-Meteo `wind_direction_10m` | ❌ cần tải (CDS) |
| B-fuel | NDVI/EVI (MOD13A1), NDII/NDWI (MOD09A1, đại diện độ ẩm nhiên liệu sống), LST ngày (MOD11A1): giá trị, độ lệch so với khí hậu, xu hướng 16–32 ngày. Lấy as-of t0 trừ độ trễ công bố | Planetary Computer | ❌ cần tải |
| B-cloud | Mây dự báo lúc vệ tinh bay qua (13–14h và 01–02h giờ VN) cho các ngày đích | Open-Meteo previous-runs (pool sai số 64 ô) | ❌ cần tải (khoảng 2 giờ) |

**Mô hình**
- LightGBM cấu hình `regularised`, một mô hình cho mỗi khung.
- Thử thêm một mô hình chung cho nhiều khung, với lead là một đặc trưng.

**Chọn vùng**
- Xếp hạng theo xác suất đã hiệu chỉnh (isotonic trên năm tinh chỉnh).
- Chọn N vùng, hai vùng không nằm sát nhau.
- Mức N vận hành sẽ chọn trên năm tinh chỉnh, tại điểm mà độ phủ thêm của mỗi vùng giảm mạnh.

**KPI và quy tắc chấp nhận** (ghi ra file trước khi xem kết quả)
- KPI chính: % vụ mới được phủ trong 3×3 tại N = 20 / 40 / 80, paired bootstrap theo ngày, gộp 2023 và 2024.
- Mốc so sánh: xếp hạng theo p của v3 trên cùng các ô sạch.
- **Chấp nhận** khi độ phủ tại N = 40 có CI 95% > 0 ở cả 24h và 72h, và không giảm ở N = 20 hay N = 80 (cận trên CI ≥ 0).
- Báo cáo thêm:
  - tỷ lệ vùng trúng (vùng có cháy / tổng số vùng);
  - độ phủ 5×5;
  - độ phủ theo vùng địa lý và theo tháng;
  - so sánh với Nesterov, tần suất cháy và chọn ngẫu nhiên.

## 3. Tầng A — điểm nóng (ưu tiên 2)

| Biến thể | Thêm vào WBNnR | Nhắm vào |
|---|---|---|
| A0 | (không thêm, đây là v3) | mốc |
| A1 | Chu kỳ đốt (số đợt trong 30/90 ngày, độ dài đợt, khoảng cách điển hình giữa các đợt) + lân cận theo 8 hướng / độ dốc | tái phát (48% số FN), lân cận (29% số FN) |
| A2 | A1 + gió theo hướng (B-wind) | lửa lan sang ô kề |
| A3 | A2 + nhiên liệu (B-fuel) | các FN có p < 0,05 |
| A4 | A3 + mây lúc vệ tinh bay qua (B-cloud) | khả năng vệ tinh quan sát được ngày đích |

**Quy tắc chấp nhận**, giữ như v3:
- ΔTP tại ngân sách FP có CI > 0 ở ít nhất 2 khung, và cận trên ≥ 0 ở cả 3 khung, gộp 2023 và 2024.
- Thêm điều kiện mới: **độ phủ vụ mới của riêng tầng A không được giảm**.

## 4. Kết hợp và đánh giá toàn hệ thống

Báo cáo cuối luôn có **ba bảng tách rời**:
1. **Tầng A:** precision / recall / PR-AUC nghiêm theo ô-ngày, tách theo nhóm đang cháy / tái phát / lân cận / mới và theo vùng.
2. **Tầng B:** độ phủ vụ mới, tỷ lệ vùng trúng, diện tích các vùng mỗi ngày.
3. **A ∪ B:** độ phủ vụ mới của toàn hệ thống; tổng diện tích cảnh báo mỗi ngày (km²); so sánh với Kiểm lâm ở cùng diện tích.

Thước đo có dung sai (3×3 ± 1 ngày) chỉ được báo cáo **tách riêng**. Không dùng nó để thay cho KPI nghiêm của tầng A.

## 5. Quy trình chạy

| Bước | Việc | Chạy ở đâu | Đầu ra |
|---|---|---|---|
| **S0** | Xây mặt nạ ô sạch, nhãn khối, các đặc trưng B-blk / B-dist / B-hist / A1 (chỉ từ dữ liệu có sẵn). Kiểm tra rò rỉ dữ liệu (mọi đặc trưng tính as-of t0) | CPU máy | `data/05_multimodal_fusion/g010/v4_feats/` |
| **S1** | **Sàng lọc trên máy:** tầng B với B-base so với B-base + blk + dist + hist; tầng A với A0 so với A1. Fold B, khung 24h và 72h, âm 5%, LightGBM 4 luồng, mmap. Bỏ các nhóm không giúp gì | CPU máy | bảng sàng lọc |
| **S2** | Tải dữ liệu mới: Open-Meteo hướng gió và mây cho 64 ô (pool sai số); ERA5-Land u10/v10 lúc 06/09 UTC giai đoạn 2011–2026 (**cần tài khoản CDS**); MODIS NDVI/NDII/LST qua Planetary Computer | máy (I/O) | parquet trong `data/v4/interim/` |
| **S3** | **Một phiên Modal:** các biến thể tầng B và tầng A còn lại sau S1 và S2, trên fold A và B, cả 3 khung (dự kiến 30–50 job) | Modal CPU | `runs_v4/` |
| **S4** | Đánh giá theo quy tắc ở mục 2 và 3. Quyết định ghi ra file trước | CPU máy | `g010_v4_decision.json`, báo cáo |
| **S5** | Trên cấu hình thắng: gộp 5 seed, dò Optuna nhỏ (≤ 40 lượt trên năm tinh chỉnh); rồi train fold F (dữ liệu ≤ 2024) cho tầng A và B | 1 phiên Modal | mô hình cuối |
| **S6** | **Test sạch mới:** chạy ngầm, chưa phát cảnh báo, từ 01/2027 với dự báo Open-Meteo thật cho đủ 2.793 ô. Mùa cao điểm tháng 2–4/2027 là phép thử chính. Đánh giá hằng tháng | CPU máy hằng ngày | báo cáo test sạch |

**Điểm dừng:**
- Sau S1: nếu tầng B với dữ liệu sẵn có **không** tăng độ phủ tại N = 40 rõ rệt trên fold B, thì đưa B-fuel và B-wind lên trước khi dùng Modal.
- Sau S4: nếu không có biến thể nào đạt quy tắc chấp nhận, thì giữ v3 cho tầng A và dùng tầng B với p của v3 (đã cho 52% tại N = 40).

## 6. Không làm lại (đã có bằng chứng âm)

- Stacker nhiều mô hình
- Lớp L2 không gian đẳng hướng (E5)
- Giảm trọng số mẫu âm "suýt trúng" (E3)
- Refit ×2
- Khí hậu học làm nền
- Âm ×6
- Ngưỡng riêng theo vùng
- Focal loss
- Đặc trưng mây quá khứ
- Mạng nơ-ron ConvLSTM / U-Net: chỉ làm sau S5, nếu còn credit GPU, và chỉ dùng làm thành phần blend.

## 7. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| S-NPP ngừng phát hiện điểm cháy từ 02/11/2026, nhãn vận hành chuyển sang NOAA-20/21 | Đo tỷ lệ phát hiện N20 so với S-NPP trên giai đoạn trùng nhau; hiệu chuẩn lại trong test sạch |
| Lỗ hổng FIRMS tháng 8–9/2026 | Đánh dấu `label_valid` = 0 cho giai đoạn này |
| Chưa có tài khoản CDS | Làm B-fuel và B-cloud trước; B-wind sau |
| Modal sắp hết credit | Sàng lọc trên máy (S1); chỉ 2 phiên Modal (S3, S5) |
| RAM máy thấp (khoảng 2,5 GB trống) | Dùng mmap, chỉ fold B, âm 5% khi sàng lọc |
| Chọn mô hình theo nhiều lần thử trên 2023/2024 | Quyết định ghi trước; test sạch 2027 là phán quyết cuối |

## 8. Kỳ vọng (ước lượng, phải đo mới biết)

- **Tầng B:** độ phủ vụ mới tại N = 40 tăng từ 52% lên khoảng **60–65%** ở khung 24h, nhờ nhãn khối, đặc trưng khoảng cách tới lửa và nhiên liệu.
- **Toàn hệ thống A ∪ B:** độ phủ vụ mới tăng từ 18% lên **trên 55%**, với tổng diện tích cảnh báo khoảng 10 nghìn km² (ô điểm nóng) cộng 44 nghìn km² (vùng chú ý).
  - Diện tích này vẫn nhỏ hơn 92 nghìn km²/ngày mà Kiểm lâm cảnh báo ở cấp ≥ III.
- **Tầng A:** PR-AUC 24h tăng từ 0,27 lên khoảng 0,28–0,30 nếu gió và nhiên liệu đều có tác dụng.
- **Không thể đạt 100% vụ mới được phủ:**
  - 5% số đám cháy hoàn toàn cô lập, không có tín hiệu nào báo trước.
  - Nhãn VIIRS bị mây che.
  - Nhiều đám cháy chỉ có 1 điểm vệ tinh.
  - Mục tiêu đúng là **tối đa độ phủ ở một diện tích chấp nhận được**, và báo cáo rõ phần còn sót.

## 9. Kết quả sàng lọc S1 (CPU máy, 23/12/2026)

Mọi lần chạy dùng LightGBM cấu hình "regularised" như v3. Âm mẫu 5%, sai số NWP giả lập lấy từ pool 2024. Khoảng tin cậy 95% tính bằng bootstrap theo ngày, ghép cặp.
Script: `ml_pipeline/06_grid010/15_g010_v4_screen.py`. Đặc trưng: `14_g010_v4_build_features.py` (47 mảng, `data/v4/cube/v4feat/`).
Độ phủ cháy mới (CovN) là tỉ lệ vụ cháy mới có ít nhất 1 ô trong vùng 3×3 được cảnh báo, khi chọn N vùng/ngày bằng NMS trên ô sạch.

**Kiểm tra lại cách sàng lọc.** A_base (đặc trưng v3) trên fold B đạt PR-AUC 24h 0.2519, còn v3 chạy trên Modal đạt 0.2551. Hai số khớp nhau, nên cách sàng lọc trên máy dùng được.

**A_new (thêm đủ 5 nhóm mới) so với A_base:**

| | fold B (eval 2024) | fold A (eval 2023) |
|---|---|---|
| ΔPR-AUC 24h | +0.0023 [+0.0005, +0.0041] | −0.0002 [−0.0025, +0.0017] |
| ΔPR-AUC 72h | +0.0018 [+0.0008, +0.0029] | +0.0019 [+0.0007, +0.0029] |
| ΔCov40 24h | +0.007 (không ý nghĩa) | +0.011 [−0.000, +0.021] |
| ΔCov40 72h | +0.010 (có ý nghĩa) | +0.005 (không ý nghĩa); Cov20 +0.005 (có ý nghĩa) |

Kết luận: các nhóm mới giúp **thật nhưng rất nhỏ**, khoảng +0.5% PR-AUC tương đối. Ở 72h kết quả ổn định trên cả 2 fold. Ở 24h kết quả không ổn định.

**Ablation từng nhóm (fold B):** bỏ riêng từng nhóm hist / dist / wind / soil / modis thì không nhóm nào thay đổi có ý nghĩa, cả PR-AUC lẫn Cov40. Các nhóm mang thông tin trùng nhau, phần lớn cùng nói "lửa ở gần và vừa mới cháy". Đặc trưng mạnh nhất là `dist_ff_1d`, `upw_ff_3d`, `ep_since_start`, `dist_any_3d`, `ep_ratio`. MODIS và độ ẩm đất không có trong nhóm đứng đầu.

**Gió dự báo (Open-Meteo 2024, pool sai số gió ghép với pool v3):**
- So với gió ERA5, sai số hướng gió trung vị là 8,8° ở lead 1. RMSE của u/v vào khoảng 1 m/s.
- Thêm u/v dự báo và "áp lực lửa xuôi gió theo gió dự báo" không làm thay đổi kết quả:
  - 24h: ΔPR −0.0006; ΔCov40 +0.004 (không ý nghĩa).
  - 72h: ΔPR +0.0006; ΔCov80 −0.005.
- → **Loại.** Gió ERA5 tại t0 (nhóm wind) đã đủ.
- Mây dự báo không thử: ERA5-Land không có mây "thật" để làm pool, và srad dự báo đã mang tín hiệu mây.

**Tầng B tách riêng:** đều thua việc xếp hạng bằng xác suất p của mô hình chính.

| Biến thể tầng B | ΔCov40 24h | ΔCov40 72h |
|---|---|---|
| B (chỉ ô sạch, nhãn khối 3×3) | −3,5 điểm | −4,1 điểm |
| B2 (nhãn khối 3×3, mọi ô) | −3,4 điểm | −4,6 điểm |
| Aw (positive ô sạch × 3) | −1,6 điểm | −1,2 điểm |

→ Tầng B **là chính sách chọn vùng**: NMS trên ô sạch theo p của mô hình A. Đây không phải một mô hình riêng.

**Quyết định:**
1. Mô hình v4 = WBNnR + 5 nhóm đặc trưng mới. Giữ cả 5 nhóm, vì bỏ nhóm nào cũng không lợi hơn và 72h có lợi ổn định. Bỏ gió dự báo.
2. Yêu cầu "vụ cháy mới phải có ô được cảnh báo gần đó" giải quyết bằng **số vùng/ngày** của chính sách tầng B, chứ không phải bằng đặc trưng. Cov 24h: N=20 → 0,35; N=40 → 0,53; N=80 → 0,73.
3. Lợi ích của đặc trưng quá nhỏ để đáng một phiên Modal ablation hai fold (bước S3 cũ) → **bỏ S3**. Nếu cần train fold F để vận hành thử thì làm trên CPU máy, mỗi cửa sổ vài phút. Test 2025–26 đã dùng, nên đánh giá sạch chờ chạy chế độ bóng (shadow mode) từ 01/2027.
4. Muốn tăng độ chính xác đáng kể thì phải đổi **nhãn** hoặc **dạng mô hình**, không phải thêm đặc trưng dạng bảng:
   - nhãn hợp nhất VIIRS + MODIS (+ AHI);
   - mô hình không gian kiểu CNN/ConvLSTM trên lưới.
