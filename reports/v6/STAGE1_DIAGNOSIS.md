# Giai đoạn 1: chẩn đoán kiến trúc và hiệu năng VNFire (chỉ đọc, $0 Modal, 23/12/2026)

Mọi con số dưới đây tính lại ở máy từ cache có sẵn. Script nháp: `diag1.py`, `board.py`, nằm ngoài repo.

## 1. Kiến trúc đang chạy

**Không có ensemble, stacking hay blending.** Mỗi tầm dự báo dùng **một** mô hình LightGBM, sau đó qua hai lớp hậu xử lý cố định:

```
p_raw = LightGBM(đặc trưng tới as-of t0 [+ thời tiết dự báo của ngày T])
p     = Isotonic_lead(p_raw)        # hiệu chuẩn trên val 2024, theo từng lead
cảnh báo = p ≥ ngưỡng_lead          # ngưỡng F1 tối đa trên val 2024 (lead 1 ≈ 0,15)
```

| thành phần | file | vai trò |
|---|---|---|
| `fire_nwp` | `models/v4/fire_nwp.txt` | **Bản phục vụ lead 1–7** khi có dự báo Open-Meteo (`vnfire/ops/daily.py:170-176`). 160 đặc trưng = lõi + 7 biến thời tiết dự báo. Khi huấn luyện, thời tiết dự báo được giả lập bằng ERA5 cộng sai số Open-Meteo 2024 bốc mẫu (`vnfire/features/nwp_error.py`). |
| `fire_core_s` / `fire_core_l` | `models/v4/fire_core_{s,l}.txt` | Dự phòng khi không có NWP. `_s` cho lead ≤ 14, `_l` cho lead 21–90 (định tuyến trong `meta.json["routes"]`). Cũng là mô hình dùng cho trang Tra cứu (hindcast strict). |
| `calibrators.json` | `models/v4/` | Isotonic theo lead (`forecaster.py:155-163`). |
| `thresholds` | `models/v4/meta.json` | Ngưỡng F1 theo lead; v5.0 không có ngưỡng theo vùng. |
| `downscale_1km.txt` + `grid005.json` | `models/v4/`, `vnfire/models/grid005.py` | Lớp 0,05° = P(ô 0,1°) × g(S). Chỉ phân bổ lại rủi ro trong ô, không phải mô hình dự báo riêng. |
| `rain_core` | | Dự báo mưa, minh hoạ giới hạn dự báo; không tham gia quyết định cháy. |

Hàm mục tiêu `binary`; dừng sớm theo average precision (`vnfire/models/train.py:33-73`).
- `fire_core_s`/`_l`: dùng cấu hình "regularised" (`num_leaves` 63, `learning_rate` 0,02, `min_data_in_leaf` 2000, `extra_trees`), được chọn trên val.
- `fire_nwp`: dùng cấu hình gốc (`num_leaves` 127, `learning_rate` 0,04, `min_data_in_leaf` 300). Lấy mẫu âm 3–5 % với trọng số mẫu = 1/tỷ lệ lấy mẫu (`samples.py:285-325`), tức không dùng `scale_pos_weight` hay focal loss.

**Khác biệt giữa các phiên bản:**

| bản | cấu hình | ghi chú |
|---|---|---|
| v4.2 (`models/v4_2`) | 143 đặc trưng lõi / 150 có NWP; không trọng số vùng | |
| **v5.0** (`models/v4`, đang chạy) | v4.2 + 10 đặc trưng cấp vùng (`r_*`); trọng số mẫu dương theo vùng α = 0,5 (`VNFIRE_REGION_WEIGHTS`) | Làm tăng ĐB sông Hồng, ĐBSCL, miền Bắc; giảm Tây Nguyên, Nam Trung Bộ. |
| "v4.2 + NWP" | chính là `fire_nwp` của v4.2 | Không phải bản riêng. |
| S2 (chỉ thí nghiệm) | **Stacking duy nhất trong dự án:** hồi quy logistic trên logit của 3 LightGBM thí nghiệm (X6_combo, X4_newspec, X0b_v42ref) + cờ "ô đang cháy" (`scripts/v6_test_once.py:51-56`, khớp trên val 2024) | Chưa phát hành, chỉ có lead 1. |

**Các thành phần cũ (v3) có trộn trọng số nhưng KHÔNG nằm trong đường quyết định hiện tại:**
- `ml_pipeline/models/weather_risk/train_weather_risk.py:113`: 0,5 LightGBM + 0,5 CatBoost.
- `ml_pipeline/models/thermal_anom/thermal_detector.py:123`: 0,55 IsolationForest + 0,45 autoencoder.
- `models/fusion/multimodal_fusion_*`.

Nhánh v3 đã bị khoá trên web ("v3 lưu trữ").

## 2. Nhãn và dữ liệu

- **Nhãn** (`vnfire/ingest/firms.py:1-30`, `:425-460`): ô 0,1° (2.793 ô rừng) × ngày theo giờ Việt Nam. Ô-ngày được gán = 1 khi có ≥ 1 điểm cháy VIIRS 375 m thoả các điều kiện sau:
  - Chỉ dùng một vệ tinh mỗi ngày: S-NPP, khi thiếu thì NOAA-20, rồi NOAA-21.
  - `type == 0` và `confidence` khác "low".
  - Điểm nằm trên lớp phủ **rừng**: WorldCover 10/95, hoặc 20/30 với Hansen treecover2000 ≥ 30 %.
  - Không nằm trong bán kính các nguồn nhiệt công nghiệp đã khai báo (`configs/regions_vn.yaml`).
  - Không có ngưỡng nhiệt hay FRP.
  - Ngày vệ tinh không có dữ liệu bị đánh dấu không hợp lệ (`label_valid`), không bị coi là "không cháy".
- **Mất cân bằng lớp:**

| tập | ngày | ô-ngày | ô-ngày cháy | tỷ lệ dương | ô cháy/ngày |
|---|---|---|---|---|---|
| train 2012-03 → 2023 | 4.276 | 11.942.868 | 260.605 | **2,18 %** | 60,9 |
| val 2024 | 362 | 1.011.066 | 19.877 | **1,97 %** | 54,9 |
| test 2025 → 10/12/2026 | 648 | 1.809.864 | 31.838 | **1,76 %** | 49,1 |

- **Tín hiệu nhiễu và thiếu nhãn** (đo từ cube đặc trưng):
  - 12–16 % ô-ngày cháy có điểm đốt **đất nông nghiệp** trong cùng ô trong 7 ngày (agro_7d > 0): rủi ro gán nhầm đốt nương, đốt thực bì thành cháy rừng.
  - Nhãn "mở rộng" (mọi VIIRS trên rừng và cây bụi) nhiều gấp **1,4–1,8 lần** nhãn gốc: ranh giới "rừng" theo bản đồ 2021 + 2000 quyết định đáng kể số dương.
  - Chỉ 13–18 % ô-ngày cháy được MODIS thấy cùng ngày. MODIS thô hơn nên đây không phải bằng chứng sai, nhưng cho thấy nhiều vụ chỉ là 1–2 pixel nhỏ.
  - **Thiếu nhãn:** trong 38 vụ báo chí test đủ địa bàn, **16 vụ (42 %) vệ tinh không thấy** (mây, cháy dưới tán, cháy nhỏ). Các vụ này bị coi là "không cháy" trong nhãn.
  - Không có file `manual_seed_events_gaps.csv`; 23 dòng gap đã được gộp vào `data/v4/raw/press_news/manual_seed_events.csv` (mã gap_01…gap_23).

## 3. Hiện trạng (lead 1)

- Ngưỡng "val" = ngưỡng F1 chọn trên val 2024, áp nguyên cho test.
- "Trần F1" = F1 tốt nhất nếu được chọn ngưỡng ngay trên tập đó; chỉ để chẩn đoán, không được dùng để chọn.
- Dòng "lõi" = mô hình không dùng NWP. Với train, đây là số **trong mẫu** (lấy từ `data/v4/lookup`).

| mô hình | tập | ROC-AUC | PR-AUC | Brier | P/R/F1 @0,5 | P/R/F1 @ngưỡng val (ô/ngày) | trần F1 | recall top 5 % / 10 % |
|---|---|---|---|---|---|---|---|---|
| v5.0 lõi | train (trong mẫu) | 0,928 | 0,333 | 0,0172 | 69,2 / 8,8 / 15,7 | 34,3 / 42,7 / 38,0 (76) | 38,1 | 40,3 / 58,5 |
| v5.0 lõi | val | 0,900 | 0,215 | 0,0170 | 57,2 / 3,6 / 6,8 | 25,8 / 32,7 / 28,8 (70) | 28,8 | 36,1 / 53,3 |
| v5.0 lõi | test | 0,890 | 0,178 | 0,0156 | 60,6 / 1,7 / 3,3 | 25,7 / 22,8 / 24,2 (44) | 25,4 | 36,4 / 52,7 |
| v4.2 lõi | train / val / test | 0,924 / 0,898 / 0,887 | 0,318 / 0,211 / 0,170 | | | 37,1 / 28,2 / 22,9 (F1) | | 39,9 / 36,3 / 36,4 (top 5 %) |
| **v5.0 + NWP (phục vụ)** | val | 0,909 | 0,237 | 0,0167 | 58,4 / 4,9 / 9,0 | 27,1 / 34,2 / **30,2** (69) | 30,3 | 37,2 / 54,8 |
| **v5.0 + NWP (phục vụ)** | test | 0,904 | 0,205 | 0,0153 | 61,1 / 2,6 / 5,0 | 27,0 / 27,6 / **27,3** (50) | 27,7 | 37,8 / 55,0 |
| v4.2 + NWP | val / test | 0,910 / 0,904 | 0,240 / 0,206 | 0,0167 / 0,0153 | | 30,6 / 27,3 (F1) | 30,6 / 27,7 | 37,9 / 37,8 (top 5 %) |
| S2 (isotonic) | val / test | 0,914 / 0,908 | 0,247 / 0,213 | 0,0166 / 0,0152 | | 31,5 / 28,4 (F1) | 31,5 / 28,6 | 38,3 / 38,7 (top 5 %) |

**Train có NWP: chưa có.** Muốn có cần dự đoán `fire_nwp` trên 2012–2023 với sai số NWP bốc mẫu (`inject_nwp`), khoảng 12 triệu dòng, nên chạy trên Modal (~$0,1) hoặc trên một mẫu ngày ở máy.

**Mốc tham chiếu đơn giản** (cùng nhãn, cùng lưới):

| | train | val | test |
|---|---|---|---|
| Lặp lại hôm qua (hôm qua cháy → hôm nay cháy): F1 | 26,4 | 19,7 | 18,5 |
| Khí hậu (tần suất cháy theo ngày trong năm của ô): ROC / PR / top 5 % | 0,904 / 0,228 / 35,0 (trong mẫu) | 0,863 / 0,161 / 31,1 | 0,829 / 0,102 / 28,7 |
| Ô-ngày cháy mà hôm trước ô không cháy | 73,6 % | 80,3 % | 81,5 % |

Vụ báo chí: xem `MODEL_COMPARISON_BOARD.md` mục 4. Trên test, 32 vụ chấm được với v5.0 + NWP:
- Trung vị hạng của ô chính xác: 23,3 % (chọn ngẫu nhiên: 50).
- Trung vị hạng của ô tốt nhất trong 3×3: 10,0 % (ngẫu nhiên: 7,4).
- 11/32 vụ có ô 3×3 lọt top 5 % (ngẫu nhiên: 37 % khả năng).

### Nguyên nhân gốc (xếp theo mức ảnh hưởng ước lượng từ số liệu)

1. **Bài toán là đoán chỗ bắt lửa, không phải đoán chỗ đang cháy.** 80 % ô-ngày cháy là ô hôm trước không cháy, và phần lớn do con người gây ra (đốt nương, đốt thực bì). Thời tiết nói được khi nào dễ cháy, không nói được chính xác ô nào sẽ bị đốt. Mô hình đã hơn rõ các mốc đơn giản: PR-AUC test 0,205 so với khí hậu 0,102; F1 27,3 so với lặp lại hôm qua 18,5.
2. **Mất cân bằng cực đoan (1,8 % dương), nên F1 và PR-AUC có trần thấp.** PR-AUC 0,205 đã gấp **11,7 lần** tỷ lệ ngẫu nhiên. ROC-AUC 0,90 đã cao, nhưng phần lớn đến từ các ô "dễ loại" (mùa mưa, vùng ít cháy): chỉ dùng khí hậu cũng được 0,83–0,90. Vì vậy ROC-AUC không phải thước đo nên đẩy thêm.
3. **Nhiễu và thiếu nhãn:**
   - Vệ tinh bỏ sót 42 % vụ báo chí test. Mô hình cảnh báo đúng những vụ đó vẫn bị chấm là báo nhầm, nên precision thực tế bị đánh giá thấp.
   - Có lẫn đốt nông nghiệp: 12–16 % ô-ngày dương có điểm agro trong 7 ngày.
   - Bất định lớp phủ: nhãn mở rộng gấp 1,8 lần nhãn gốc.
4. **Lệch phân phối theo thời gian:** PR-AUC lõi đi từ 0,33 (train, trong mẫu) xuống 0,21 (val) và 0,18 (test).
   - Tỷ lệ cháy giảm: 2,18 → 1,97 → 1,76 %.
   - Ngay cả mô hình khí hậu cũng tụt: 0,16 trên val xuống 0,10 trên test, tức 2025–2026 ít cháy lặp ở chỗ cũ hơn.
   - Từ 02/11/2026 nhãn chuyển sang vệ tinh NOAA-20.
   - Khoảng chênh train–val là phần quá khớp bình thường của LightGBM với 153 đặc trưng.
5. **Ngưỡng không phải nguyên nhân.** Ngưỡng 0,5 vô nghĩa (recall chỉ 2–5 %) và không được dùng. Ngưỡng F1 chọn trên val cho F1 test 27,3, so với trần 27,7, chỉ hụt 0,4 điểm. Đổi ngưỡng chỉ dịch chuyển giữa precision và recall, không nâng được F1.
6. **Độ chi tiết của phép chấm rất gắt:** phải trúng đúng ô 11 km và đúng ngày. Sai lệch vị trí hay ngày chỉ một ô cũng bị tính trượt. Xem đề xuất D0.

### Vì sao không so thô với "~60 %" của v2.pcccr.vn

- Trang chủ v2.pcccr.vn (đọc lúc 23/12/2026):
  - Cục Lâm nghiệp và Kiểm lâm công bố **cấp nguy cơ III/IV/V theo xã**, dựa trên số ngày không mưa và thời tiết khô hanh (chỉ số kiểu Nesterov), kèm đếm điểm cháy vệ tinh trong và ngoài rừng.
  - **Không thấy con số độ chính xác nào** trên trang chủ. Tôi không xác minh được nguồn của "~60 %".
- Nếu "~60 %" là tỷ lệ điểm cháy nằm trong vùng được cảnh báo, thì nó phụ thuộc diện tích cảnh báo. Phép mô phỏng phương pháp Nesterov của Kiểm lâm trên cùng lưới, cùng nhãn và cùng các ngày test (`reports/v4_2/compare_kiemlam.json`, mô hình lõi v4.2 lead 1) cho thấy:

| mức | ô cảnh báo/ngày (diện tích) | Kiểm lâm (Nesterov): recall / precision | VNFire cùng diện tích: recall / precision | VNFire cần bao nhiêu ô để bằng recall Kiểm lâm |
|---|---|---|---|---|
| ≥ cấp III | 750 (27 %) | **53,8 % / 3,5 %** | **80,6 % / 5,3 %** | 293 ô (39 % diện tích của Kiểm lâm) |
| ≥ cấp IV | 480 (17 %) | 40,2 % / 4,1 % | 68,0 % / 7,0 % | 167 ô |
| cấp V | 279 (10 %) | 28,6 % / 5,0 % | 52,0 % / 9,2 % | 93 ô |

  Như vậy một con số recall 50–60 % có thể đạt được chỉ nhờ cảnh báo một phần tư cả nước mỗi ngày, với precision 3,5 %. Còn "accuracy" thì luôn khoảng 98 % vì 98 % ô-ngày không cháy.
- **Cách so công bằng trước hội đồng:**
  1. Cùng lưới, cùng nhãn (VIIRS trên rừng), cùng các ngày, cùng tầm báo trước.
  2. So **ở cùng ngân sách cảnh báo** (cùng số ô/ngày): recall, precision và số ô-ngày cháy bắt được.
  3. Thêm đường PR và đường "tỷ lệ cháy bắt được theo % diện tích cảnh báo", và luôn kèm các mốc khí hậu, lặp lại hôm qua và ngẫu nhiên.
  4. Nêu rõ phần của Kiểm lâm ở đây là **mô phỏng** phương pháp Nesterov, không phải bản tin thật của họ. Muốn có số chính thức cần bản tin cấp xã lưu trữ của Cục.

## 4. Kế hoạch Giai đoạn 2 và 3 (chờ duyệt)

**Ràng buộc quy trình:** test 2025+ **đã được mở** (C2, TEST_ONCE và bảng so sánh), nên không còn hoàn toàn độc lập. Đề xuất:
- (a) Chọn mọi thứ bằng kiểm định chéo theo thời gian: train ≤ 2022 → chấm 2023, train ≤ 2023 → chấm 2024; lấy trung bình hai lượt.
- (b) Báo cáo test 2025+ một lần, ghi rõ "đã từng xem".
- (c) Giữ thêm một tập giữ lại mới: dữ liệu NRT sau 10/12/2026, nhỏ, sẽ dày hơn khi vào mùa khô 2027.

Mức tác động dưới đây là ước đoán dựa trên các thí nghiệm v5/v6 đã có, chưa đo; chi phí Modal là trần theo timeout, profile `ngocthaodn0109` (còn $17,37 trước ngưỡng $18).

| # | thử nghiệm | dự đoán tác động | rủi ro | chi phí / thời gian |
|---|---|---|---|---|
| D0 | **Chấm thêm theo dung sai không-thời gian:** trúng 3×3 ô hoặc ±1 ngày, ở cấp vụ cháy (gộp ô-ngày liền kề), song song với cách chấm chặt hiện tại | Phản ánh "bắt đúng" theo nghĩa vận hành; F1 theo vụ sẽ cao hơn nhiều so với F1 ô-ngày (chưa đo) | Phải báo cáo hai cách chấm song song, không thay thế | $0, ở máy, ~2 giờ |
| D1 | **Điểm vận hành:** F1, F1.5, F2 tối đa và ngân sách top-K (52 / 140 / 279 ô), chọn trên val; ngưỡng theo vùng | F1 gần như không đổi (trần chỉ hơn 0,4); F2 đổi precision lấy recall có kiểm soát | Thấp | $0, ở máy, ~1 giờ |
| D2 | **Trộn hạng v4.2 + v5.0 (+ X6/S2):** trọng số chọn trên val/time-CV; hoặc chọn mô hình theo vùng cố định trước | R̄ +0,3–0,7 (như S2), giảm đánh đổi giữa các vùng | Quá khớp trọng số; ĐB sông Hồng có n nhỏ | $0 với lead 1 (cache có sẵn); ~$0,3 nếu cần lead 2–3 |
| D3 | **Làm sạch nhãn:** loại điểm "lặp lại tại cùng pixel nhiều năm ngoài mùa cháy" và điểm sát đất nông nghiệp; thử nhãn mở rộng trong train (đã có `VNFIRE_LABEL=ext`) | Precision tăng nhẹ, PR-AUC ±0,01; phải chấm trên **cả** nhãn gốc lẫn nhãn sạch | Đổi nhãn có thể "tự làm đẹp" số liệu; bắt buộc giữ nhãn gốc để báo cáo | ~$0,1–0,3 mỗi biến thể + nạp lại FIRMS trên volume |
| D4 | **Mất cân bằng:** `scale_pos_weight`, focal loss, vùng đệm ±1 ô/±1 ngày cho mẫu dương (nhãn mềm), PU-learning nhẹ (coi ô cảnh báo không có điểm cháy là "không rõ") | Với thước đo xếp hạng thường ≈ 0; vùng đệm có thể giúp phép chấm dung sai | Lệch hiệu chuẩn (cần hiệu chuẩn lại) | ~$0,03 mỗi thí nghiệm (8c) |
| D5 | **Đặc trưng:** vùng lân cận 5×5, VPD/khô hạn trễ 14/30 ngày, chênh NWP − ERA5, lịch sử cháy nhiều năm của ô; ablation bỏ nhóm đặc trưng | Nhỏ: v6 X2/X3/X5 không tăng; phần lớn đã có (153 đặc trưng, nb1/nb2, cửa sổ 3–90 ngày) | Quá khớp khi có nhiều đặc trưng | ~$0,03 mỗi thí nghiệm |
| D6 | **Họ mô hình khác:** CatBoost/XGBoost cùng đặc trưng, rồi trộn hạng với LightGBM | +0,1–0,4 R̄ khi trộn | Thời gian huấn luyện | ~$0,1–0,4 mỗi mô hình |
| D7 | **Bản phát hành cuối:** huấn luyện lại gồm cả 2024 (train ≤ 2024) sau khi đã chốt cấu hình | Thường giúp 2025+ vì gần hơn về thời gian | Mất val để hiệu chuẩn; phải hiệu chuẩn bằng OOF | ≤ $1,90 mỗi bản (16c/64G, 1,5 giờ) |

Thứ tự đề xuất: D0 → D1 → D2 ($0, ở máy, trả lời nhanh câu "bắt đúng"), rồi D3/D4/D5/D6 trên Modal (tổng trần khoảng $3), cuối cùng D7 (≤ $1,90) và xuất lookup (~$0,12).

**Giai đoạn 3 (giao diện):** trang "Đánh giá mô hình" gồm:
- Thanh trượt ngưỡng hoặc ngân sách, hiển thị P/R/F1 và số ô-ngày bắt được theo ngưỡng. Tính sẵn đường PR từ cache val/test, nên không tốn chi phí khi chạy.
- Đường PR, ROC và đường hiệu chuẩn.
- Bảng train/val/test trước–sau.
- Bảng so với Kiểm lâm ở cùng diện tích.
- Bản đồ ba lớp bật/tắt (dự báo / điểm nhiệt / vụ báo chí).

Commit checkpoint trước khi sửa; giữ API tương thích.
