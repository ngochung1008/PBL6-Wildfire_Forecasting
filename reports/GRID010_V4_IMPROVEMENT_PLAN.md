# GRID 0.1° — Kế hoạch v4: phân tích lỗi, tổng hợp kinh nghiệm, tài liệu liên quan và lộ trình tăng độ chính xác

*Ngày 23/12/2026. Mô hình gốc: v3 = WBNnR (LightGBM "regularised" theo từng khung 24/48/72h, NWP mô phỏng có bức xạ). Phân tích lỗi chạy trên **2023 (fold A) + 2024 (fold B)**. Test thật 2025–2026 đã dùng cho v3 nên **không mở lại**. Mọi quyết định của v4 sẽ được chọn trên các fold này.*

Script và kết quả:

| Loại | Đường dẫn |
|---|---|
| Phân tích lỗi (script) | `ml_pipeline/06_grid010/10_g010_error_analysis_v3.py` |
| Phân tích lỗi (kết quả) | `data/05_multimodal_fusion/g010/g010_v3_error_analysis.json` |
| So với Kiểm lâm (script) | `09_compare_kiemlam_v3.py` |
| So với Kiểm lâm (kết quả) | `g010_v3_vs_kiemlam.json` |

---

## 1. Phân tích lỗi của v3

Ngưỡng vận hành: isotonic trên năm tinh chỉnh, sau đó chọn ngưỡng F1 (giống v3). Số liệu gộp 2023 và 2024.

| | 24h | 72h |
|---|---|---|
| Ô-ngày có cháy | 40,287 | 100,107 |
| Cảnh báo | 59,006 | 137,285 |
| TP / FP / FN | 16,041 / 42,965 / 24,246 | 51,572 / 85,713 / 48,535 |
| PR-AUC của v3 | **0.272** | **0.427** |
| PR-AUC của "hôm qua cháy thì mai cháy" (`anyf_3d`) | 0.096 | 0.154 |
| PR-AUC khi chỉ dùng tần suất cháy 365 ngày của ô | 0.056 | 0.123 |

Mô hình **mạnh hơn hẳn** việc chỉ nhìn lửa gần đây: PR-AUC gấp khoảng 2,8 lần. Như vậy nó không chỉ đơn thuần "nhìn lửa hôm qua".

### 1.1 Báo nhầm (FP): khoảng 85% là "suýt trúng"

FP được xếp vào nhóm đầu tiên khớp, theo thứ tự ưu tiên:

| Loại FP | 24h | 72h |
|---|---|---|
| Ô đó cháy 1–3 ngày **sau** cửa sổ (đúng chỗ, sai ngày) | 16,408 (38%) | 20,977 (24%) |
| Ô **kề bên** cháy trong cửa sổ (đúng ngày, lệch khoảng 11 km) | 14,703 (34%) | 45,688 (53%) |
| Ô vừa cháy ≤3 ngày trước rồi tắt | 5,725 (13%) | 4,859 (6%) |
| **Báo nhầm thật** (không có lửa nào gần) | **6,129 (14%)** | **14,189 (17%)** |

**Ý nghĩa:**
- Phần lớn FP nằm sát đám cháy thật về không gian hoặc thời gian. Với nhãn chấm nghiêm theo đúng ô và đúng ngày, phần này **gần như là trần**, giống kết quả E5 ở lưới 0,25°.
- Để giảm FP thì cần thông tin về **hướng lan** (gió, địa hình) và **thời điểm**, thay vì một mô hình phức tạp hơn.

### 1.2 Bỏ sót (FN): nằm ở các ô "tái phát" và "ô lân cận", không phải ô đang cháy

Chế độ của ô được xác định tại t0:

| Chế độ ô tại t0 | % số đám cháy (24h) | PR-AUC 24h | Recall 24h | Số FN 24h | PR-AUC 72h | Recall 72h |
|---|---|---|---|---|---|---|
| Đang cháy (≤3 ngày) | 35% | 0.452 | 0.74 | 3,748 (15%) | 0.664 | 0.83 |
| **Tái phát** (cháy 4–30 ngày trước, 3 ngày qua yên) | **41%** | 0.192 | 0.30 | **11,523 (48%)** | 0.393 | 0.54 |
| **Lân cận** (ô sạch, lân cận có lửa trong 7 ngày) | 19% | 0.085 | 0.08 | 6,936 (29%) | 0.188 | 0.21 |
| Mới, cô lập (không có lửa xung quanh trong 30 ngày) | 5% | 0.036 | 0.03 | 2,039 (8%) | 0.117 | 0.13 |

Thêm hai quan sát:
- 48% số FN ở khung 24h có xác suất đã hiệu chỉnh < 0.05. Mô hình **không thấy** các đám cháy này, chứ không phải chỉ thiếu một chút so với ngưỡng.
- Đòn bẩy lớn nhất là nhóm **tái phát** (41% số đám cháy) và **lân cận** (19%). Ở nhóm lân cận, recall chỉ 0.08: đám cháy lan sang ô bên cạnh hầu như không được báo trước.

**Kiểm tra giả thuyết "tái phát thật ra là lửa vẫn cháy nhưng bị mây che":**
- Trong nhóm tái phát, những ô có 3 ngày qua nhiều mây nhất lại có tỷ lệ cháy ngày mai **thấp nhất**: 1.2%, so với 6.6% ở nhóm nắng nhất.
- Xác suất mô hình đưa ra đã khớp với các tỷ lệ này (p_mean 0.016 và 0.067).

→ **Giả thuyết không được ủng hộ.** Khi mây nhiều, ô ẩm hơn, và mô hình đã nắm được điều đó. Vì vậy **đặc trưng "mây quá khứ" bị hạ ưu tiên.**

Tỷ lệ cháy giảm đều theo số ngày kể từ lần cháy trước:

| Ngày kể từ lần cháy trước | 4–5 | 6–7 | 8–10 | 11–15 | 16–30 |
|---|---|---|---|---|---|
| Tỷ lệ cháy | 5.6% | 4.8% | 4.3% | 4.0% | 2.7% |

Đây là một chu kỳ đốt (đốt nương theo đợt) có cấu trúc mà các đặc trưng hiện có chỉ mô tả thô.

### 1.3 Theo vùng, tháng, mây và quy mô đám cháy (khung 24h)

**Theo vùng:**

| Vùng | PR-AUC |
|---|---|
| Tây Bắc | 0.46 |
| Tây Nguyên | 0.32 |
| Đông Bắc, Bắc Trung Bộ, Nam Trung Bộ | ≈ 0.18 |
| **Đông Nam Bộ** | **0.05** |
| **ĐB sông Hồng** | **0.05** |
| **ĐBSCL** | **0.08** |

- Ba vùng yếu nhất cộng lại chỉ chiếm 7.6% số đám cháy.
- Riêng Đông Nam Bộ có 4.7% số đám cháy nhưng chỉ nhận 0.6% số cảnh báo, và recall 0.03. Ngưỡng chung toàn quốc gần như bỏ qua vùng này.

**Theo tháng:**
- Tháng 2–4 có PR-AUC 0.33–0.37 và chiếm 60% số đám cháy.
- Tháng 6–10 chỉ đạt PR-AUC 0.07–0.13.

**Theo mây vào ngày đích** (ERA5 srad ngày t0+1):

| | Nhiều mây nhất | Nắng nhất |
|---|---|---|
| Tỷ lệ cháy | 0.12% | 5.3% (gấp 44 lần) |

- Nhãn VIIRS phụ thuộc mạnh vào việc vệ tinh có nhìn thấy mặt đất hay không. Điều này giải thích vì sao thêm **dự báo bức xạ** ở v3 có tác dụng.
- Một phần "độ chính xác" của mô hình thực chất là **dự đoán vệ tinh có quan sát được hay không**. Khi báo cáo cần nói rõ điều này.

**Theo quy mô:**
- 64% số đám cháy ở khung 24h chỉ có **1 điểm VIIRS**. Recall ở nhóm này là 0.32, so với 0.55 ở các đám có 2–3 điểm.
- Đám cháy lớn dễ bắt hơn. Phần lớn nhãn là các đám cháy nhỏ hoặc ngắn, vốn nhiễu hơn.

**Theo cấp Nesterov:** 18% số đám cháy rơi vào **cấp I**. Chỉ số Kiểm lâm bỏ sót toàn bộ nhóm này, còn v3 vẫn bắt được 16%.

**Độ tập trung:** 10% số ô (≈279 ô) chứa 37% số đám cháy. 68% cảnh báo hôm nay trùng với cảnh báo hôm qua.

---

## 2. Kinh nghiệm từ các lần train trước

| Thí nghiệm | Kết quả | Bài học |
|---|---|---|
| NWP mô phỏng (v2 so với không có NWP) | **+355 / +1,816 / +3,500 TP, cả 3 khung đạt** | **Thông tin mới về thời tiết ngày đích** là đòn bẩy lớn nhất từ trước tới nay |
| Dự báo bức xạ (v3) | +217 / +598 / +1,066 TP (ΔPR +0.005 / +0.007 / +0.009) | Thêm thông tin mới (mây, nắng) thì vẫn còn tăng được |
| Âm 15% so với 5% | +124 / +199 / +281 | Cho mô hình thấy nhiều mẫu âm khó thì có lợi. Tăng tới 30% thì không thêm gì |
| Stacker 5 thành phần (LGBM + XGB + CatBoost + LR) | **Thua** LGBM đơn ở 48 và 72h | Mô hình phức tạp hơn **không** giúp gì |
| E5: stacking không gian–thời gian lớp 2 (0,25°) | ≈ 0, chênh lệch OOF trong cùng năm ≤ 0.002 | Đặc trưng lân cận đẳng hướng **đã bão hoà** |
| E3: giảm trọng số mẫu âm "suýt trúng" | **Âm** (−100 đến −900 TP) | Đừng làm mềm nhãn âm khi train |
| Refit ×2 (0,1°) | 0 | Thêm một năm dữ liệu không giúp gì |
| `W_clim_ff`, khí hậu học làm nền (S1) | 0 hoặc âm | Khí hậu học đã có sẵn trong đặc trưng |
| Ngưỡng theo vùng (P2) | Tăng số cảnh báo, giảm F1, không tăng recall miền Bắc | Ngưỡng không phải vấn đề chính, thiếu **tín hiệu** mới là vấn đề |
| Train thẳng theo khung so với ghép kết quả từng ngày | ≈ ngang nhau | Cách đóng gói nhãn không quan trọng |

**Quy luật rút ra:** mọi lần tăng có ý nghĩa đều đến từ **thông tin mới đưa vào mô hình**. Mọi lần đổi kiến trúc hay mẹo huấn luyện đều cho kết quả ≈ 0 hoặc âm.

---

## 3. Tài liệu liên quan và điều rút ra cho dự án

1. **Di Giuseppe et al., Nature Communications 2025, "Probability of Fire" (PoF) của ECMWF.**
   - Mô hình XGBoost toàn cầu khoảng 9 km, đang chạy vận hành.
   - Kết luận chính: *tích hợp nguồn đánh lửa (con người, sét) và trạng thái nhiên liệu (độ dày và độ khô của thảm thực vật) quan trọng hơn thuật toán phức tạp.* Đầy đủ cả "tam giác lửa" cho kỹ năng **cao hơn tới 30%** so với chỉ dùng thời tiết.
   - Trùng với quy luật ở mục 2. Cube 0,1° hiện **chưa có biến trạng thái thực vật động nào** (không NDVI, LFMC, LST), chỉ có `swvl1`.
   - [ECMWF news](https://www.ecmwf.int/en/about/media-centre/news/2025/scientists-present-new-ml-tool-improved-fire-prediction) · [PoF toolbox 2026](https://www.ecmwf.int/en/about/media-centre/science-blog/2026/build-your-own-probability-fire-model) · [GWIS 2024](https://gofcgold.umd.edu/sites/default/files/2024-11/GWIS-2024-Milano_Francesco.pdf)
2. **Kondylatos et al., GRL 2022; Prapas et al. 2021, "Deep Learning Methods for Daily Wildfire Danger Forecasting".**
   - ConvLSTM khai thác ngữ cảnh không gian–thời gian, tốt hơn Random Forest (AUROC 0.926). Phân tích xAI cho thấy **các biến độ ẩm** đóng góp lớn.
   - Lưu ý: họ so với RF **không có** đặc trưng lân cận tự thiết kế. Ở dự án này E5 đã cho thấy phần ngữ cảnh đó gần như bão hoà, nên lợi ích của ConvLSTM ở đây nhiều khả năng nhỏ.
   - [arXiv 2111.02736](https://ar5iv.arxiv.org/html/2111.02736) · [GRL record](https://agris.fao.org/search/en/records/67497b6c7625988a37223e8f)
3. **Mesogeos (NeurIPS 2023).** Datacube 1 km × ngày, 27 biến, gồm khí tượng, **thực vật** (NDVI, LST, LAI) và con người. Đây là bộ biến chuẩn của bài toán dự báo nguy cơ ngắn hạn, và là danh mục tham chiếu để bổ sung cho cube 0,1°. [arXiv 2306.05144](https://arxiv.org/abs/2306.05144v2)
4. **Eaturu & Vadrevu, Scientific Reports 2025.** So sánh 6 mô hình dự báo cháy cho 10 nước Đông Nam Á bằng VIIRS. ConvLSTM tốt ở các nước có động lực không gian–thời gian phức tạp như **Việt Nam**, Lào, Myanmar. Tuy vậy họ đo RMSE theo số điểm cháy và so với persistence đơn giản, không phải phân loại ô-ngày. [PMC12122932](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12122932/)
5. **Cháy rừng nhiệt đới miền Bắc Việt Nam (International Journal of Wildland Fire, WF21078).** Maxent đạt AUC 0.67–0.79. Kết hợp nhiều nhóm yếu tố cho kết quả tốt hơn hệ thống chỉ dùng thời tiết. [CSIRO](https://publish.csiro.au/WF/fulltext/WF21078)
6. **Next Day Wildfire Spread (Huot et al.) và WildfireSpreadTS.** Hướng gió nằm trong nhóm đặc trưng quan trọng nhất khi dự đoán lửa lan ngày hôm sau. Cube hiện chỉ có **tốc độ** gió (u10, v10 đã bị gộp thành tốc độ). [arXiv 2112.02447](https://arxiv.org/pdf/2112.02447) · [NeurIPS 2023 D&B](https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf)
7. **Nhãn vệ tinh:**
   - NASA FIRMS: mây hoặc khói dày làm mất điểm cháy. [Earthdata](https://earthdata.nasa.gov/news/blog/impact-cloud-cover-active-fire-detections)
   - TS-SatFire: điểm cháy tích luỹ bị sót, cần hợp nhất nhiều nguồn để làm nhãn. [arXiv 2412.11555](https://arxiv.org/pdf/2412.11555)
   - Himawari AHI chụp 10 phút một lần nên thấy cả các đám cháy buổi chiều, nhưng sản phẩm JAXA mặc định phát hiện kém ở Đông Á và Đông Nam Á. Các thuật toán ML hoặc theo ngữ cảnh mới tốt hơn. [UNIST 2024](https://scholarworks.unist.ac.kr/bitstream/201301/82880/2/1_s2.0_S1569843224001389_main.pdf) · [RS 2026](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00907/article_deploy/remotesensing-18-00907.pdf)
8. **Đánh lửa do con người.**
   - Mô hình riêng cho ngày làm việc và ngày nghỉ (Tây Ban Nha).
   - Khoảng cách tới đường và vùng giáp ranh dân cư là các biến hàng đầu. [Zaguán](https://zaguan.unizar.es/record/76859/files/texto_completo.pdf) · [NHESS 2025](https://nhess.copernicus.org/articles/25/4713/2025/)
   - Đốt rơm rạ sau thu hoạch lúa là thông lệ ở Việt Nam, nên phải tách đốt nông nghiệp khỏi cháy rừng. [PMC6108186](https://pmc.ncbi.nlm.nih.gov/articles/PMC6108186) · [NOAA](https://repository.library.noaa.gov/view/noaa/59450)
9. **Mất cân bằng lớp.** Focal loss không hơn weighted cross-entropy có ý nghĩa thống kê. PR-AUC/AP là thước đo chuẩn khi dữ liệu mất cân bằng. Vì vậy **giữ cách đặt trọng số hiện tại**, không đổi hàm loss.
10. **TeleViT, FireCastNet.** Transformer và GNN có tốt hơn, nhưng cho dự báo **mùa** (1–6 tháng) ở độ phân giải thô. Không áp dụng trực tiếp cho dự báo 1–3 ngày. [TeleViT](https://arxiv.org/pdf/2306.10940) · [FireCastNet](https://arxiv.org/html/2502.01550v2)

---

## 4. Kế hoạch v4

Thứ tự ưu tiên dựa trên **(a)** nhóm lỗi lớn nhất ở mục 1, **(b)** quy luật "thông tin mới > mô hình phức tạp" ở mục 2 và PoF, và **(c)** chi phí, ưu tiên CPU máy và hạn chế dùng Modal.

### Giai đoạn 1 — đặc trưng mới **không cần tải thêm dữ liệu** (CPU máy)

**1a. Chu kỳ đốt / tái phát** (nhắm vào 41% số đám cháy và 48% số FN).
- Từ lịch sử `y_fire` và VIIRS/MODIS hiện có, tính thêm:
  - số đợt cháy trong 30/90 ngày;
  - độ dài đợt gần nhất và số ngày từ lúc đợt đó kết thúc;
  - khoảng cách điển hình giữa các đợt của chính ô đó (median, tính kiểu LOYO);
  - ô đã vượt khoảng cách điển hình hay chưa;
  - tỷ lệ năm mà ô có cháy trong ±10 ngày quanh ngày hiện tại, so với số đợt đã cháy trong mùa này ("mùa còn bao nhiêu nhiên liệu").
- Cơ sở: tỷ lệ cháy giảm đều theo `days_since_ff`, còn cube chỉ có các đếm thô (`ff_3d`, `ff_30d`, `days_since_ff`), không có cấu trúc đợt.

**1b. Lân cận có hướng** (nhắm vào nhóm lân cận: 19% số đám cháy, recall 0.08).
- Tách 8 hướng thay vì gộp chung.
- Thêm "lửa ở ô cao hơn hay thấp hơn" theo độ cao (lửa lên dốc nhanh hơn), dùng `s_px_elev_mean` của các ô lân cận.
- Thêm vòng thứ 2 theo hướng và mật độ điểm VIIRS ở mép ô.
- Cơ sở: E5 chỉ thử lân cận **đẳng hướng** ở 0,25° (25 km), nơi lửa ít khi vượt sang ô khác trong 1 ngày. Ở 0,1° (11 km) thì việc lan sang ô bên cạnh xảy ra nhiều hơn: 34–53% FP là "ô kề bên cháy".

**1c. Hiệu chuẩn và ngưỡng theo vùng** chỉ ở khâu chấm, không cần train lại.
- Isotonic theo vùng nhưng vẫn dùng một ngưỡng chung (chỉ sửa độ lệch hiệu chuẩn).
- Kiểm tra lý do Đông Nam Bộ có 4.7% số đám cháy mà chỉ nhận 0.6% cảnh báo.

**1d. Sàng lọc trên máy.**
- Train LightGBM rút gọn trên fold B, khung 24h và 72h (âm 5%, 4 luồng, mmap). Chỉ những đặc trưng tăng PR-AUC rõ ràng mới được đưa sang Modal.
- Mục đích: **giảm số lần dùng Modal.**

### Giai đoạn 2 — **dữ liệu mới** (tải trên máy hoặc Modal CPU, nặng về I/O)

| # | Dữ liệu | Đặc trưng | Nhắm vào lỗi | Cơ sở |
|---|---|---|---|---|
| 2a | **Gió theo hướng**: ERA5-Land u10/v10 lúc 13h và 16h giờ VN (2012–2026), cùng `wind_direction_10m` của Open-Meteo previous-runs cho 64 ô để làm pool sai số | Áp lực lửa **xuôi gió** từ các ô lân cận; hướng gió dự báo của ngày đích | Nhóm lân cận (19% số đám cháy), FP "ô kề bên" | Huot; WildfireSpreadTS; E5 đã đề xuất mà chưa làm |
| 2b | **Trạng thái nhiên liệu**: MODIS NDVI/EVI (MOD13A1, 16 ngày), NDII/NDWI từ MOD09A1 (8 ngày, đại diện cho độ ẩm nhiên liệu sống), LST ngày (MOD11A1); ERA5-Land `swvl2/swvl3` (ẩm đất sâu) | Giá trị hiện tại, độ lệch so với khí hậu và xu hướng 16–32 ngày. Lấy **as-of t0 trừ độ trễ công bố** để tránh dùng dữ liệu tương lai | FN mà mô hình "không thấy" (48% số FN có p < 0.05), nhóm cô lập, các tháng 5–10 | PoF (Nature Comms 2025): nhiên liệu > thuật toán, tới +30%; Mesogeos; xAI của Kondylatos (biến độ ẩm) |
| 2c | **Mây lúc vệ tinh bay qua (dự báo)**: `cloud_cover` và `cloud_cover_low` giờ 13–14h và 01–02h giờ VN cho t0+1..3 | Xác suất vệ tinh nhìn thấy mặt đất vào ngày đích | Gradient 44 lần theo mây ở ngày đích | Bức xạ ở v3 đã cho +0.005–0.009 PR-AUC; mây đúng giờ bay qua sát với nhãn hơn |
| 2d | **Đánh lửa do con người theo thời gian** (ưu tiên thấp) | Lịch thu hoạch lúa và mùa đốt nương theo tỉnh; mật độ đốt đồng ruộng ở vòng ngoài 3–5 ô; đèn đêm VIIRS DNB theo tháng | Nhóm cô lập, Đông Nam Bộ, ĐBSCL | PoF (nguồn đánh lửa), mô hình theo loại ngày ở Tây Ban Nha. Cube đã có lịch âm và ngày nghỉ, nên dự kiến chỉ tăng nhỏ |

Ghi chú:
- **Mây quá khứ bị loại** vì phép kiểm tra ở mục 1.2 không ủng hộ.
- 2a cần tài khoản CDS (`~/.cdsapirc` hiện chưa có trên máy). File ERA5 thô trước đây đã bị gộp nên mất u/v.

### Giai đoạn 3 — **một phiên Modal duy nhất** chạy ablation

- Gốc: v3 = WBNnR.
- Biến thể: +1a, +1b, +2a, +2b, +2c, và tất cả cộng lại. Mỗi biến thể chạy trên fold A và B, cả 3 khung.
- **Quy tắc chấp nhận** (giữ nguyên như v3, ghi ra file trước khi xem kết quả):
  - ΔTP tại ngân sách FP có CI 95% > 0 ở ít nhất 2 khung, và cận trên ≥ 0 ở cả 3 khung, gộp 2023 và 2024.
  - Thêm điều kiện phụ: không làm giảm PR-AUC của nhóm "đang cháy" quá 0.005.

### Giai đoạn 4 — nâng cấp mô hình trên bộ đặc trưng cuối (rẻ trước, đắt sau)

1. **Bagging theo seed** (5 seed cùng cấu hình): giảm phương sai, dự kiến chỉ +0.002–0.005 PR-AUC, rủi ro bằng 0.
2. **Optuna** trên fold A và B (num_leaves, min_data_in_leaf, feature_fraction, tỷ lệ âm, số vòng). Cấu hình `regularised` hiện tại chưa từng được dò hệ thống ở lưới 0,1°.
3. **Một mô hình chung cho nhiều lead** (lead là một đặc trưng, gộp leads 1–3) để chia sẻ dữ liệu giữa các khung. Ưu tiên trung bình vì kết quả "train theo khung hay ghép" trước đây ≈ ngang nhau.
4. **Mạng nơ-ron không gian–thời gian** (ConvLSTM hoặc U-Net trên lưới 0,1°, khoảng 160×80 ô): **chỉ làm nếu còn ngân sách GPU**, và chỉ dùng như một thành phần blend với LightGBM.
   - Kỳ vọng thấp, vì E5 cho thấy ngữ cảnh không gian đã bão hoà và stacker nhiều mô hình từng thua.
   - Tài liệu ở mục 3.2 và 3.4 cho thấy ConvLSTM tốt hơn, nhưng là so với baseline không có đặc trưng lân cận.

### Giai đoạn 5 — nhãn và cách đo (song song)

- **Nhãn phụ** từ toàn bộ cảm biến (`aux_viirs_all`: S-NPP + NOAA-20 + NOAA-21, cùng MODIS) để train đa nhiệm, hoặc dùng làm đặc trưng. **Nhãn chấm vẫn giữ nguyên** để còn so sánh được.
  - **Rủi ro vận hành:** S-NPP đã ngừng sản xuất điểm cháy từ 02/11/2026, nên nhãn ngoài thực tế đã chuyển sang NOAA-20/21. Cần đo lại tỷ lệ phát hiện của NOAA-20 so với S-NPP trên giai đoạn trùng nhau, nếu không mô hình sẽ bị lệch hiệu chuẩn.
  - Lấp lỗ hổng FIRMS tháng 8–9/2026.
- **Báo cáo thêm thước đo có dung sai**, tức sự kiện 3×3 ô ± 1 ngày (đã có `vnfire.eval.metrics.event_3x3_report`), bên cạnh thước đo nghiêm.
  - Cách này **không làm mô hình tốt lên**. Nó đo đúng hơn điều lực lượng tuần tra cần, vì 85% FP là "suýt trúng".
  - Phải trình bày tách bạch, không được gộp vào để "làm đẹp" con số.
- **Trọng số theo quy mô đám cháy** (số điểm hoặc FRP) chỉ dùng cho bản vận hành ưu tiên đám cháy lớn, không dùng cho KPI chính.

### Giai đoạn 6 — Test sạch mới

- Test 2025–2026 đã dùng, nên **Test của v4 = chạy ngầm, chưa phát cảnh báo, từ 01/2027**, với dự báo thật cho đủ 2.793 ô.
- Có thể thêm **2022 làm fold thứ ba** để tăng độ tin cậy của các quyết định.

---

## 5. Không làm lại (đã có bằng chứng âm)

- Stacker nhiều mô hình
- Stacking không gian lớp 2 đẳng hướng
- Giảm trọng số nhãn âm suýt trúng
- Refit ×2
- Khí hậu học làm nền
- Âm ×6
- Ngưỡng riêng theo vùng (chỉ chấp nhận hiệu chuẩn theo vùng)
- Focal loss
- Đặc trưng mây quá khứ

## 6. Kỳ vọng trung thực

- Các mức tăng dưới đây là **ước lượng**, chưa đo:
  - Mỗi nguồn thông tin mới tốt (gió theo hướng, trạng thái nhiên liệu) có thể cho mức tăng **cùng cỡ hoặc hơn mức của bức xạ ở v3**, tức khoảng +0.005–0.02 PR-AUC.
  - Nếu cả nhóm giai đoạn 1 và 2 đều đạt, một mục tiêu hợp lý là PR-AUC 24h trên fold tăng từ **0.27 lên khoảng 0.29–0.31**, khung 72h từ **0.43 lên khoảng 0.45–0.47**.
  - Không có gì đảm bảo các mức này. Phải đo trên fold rồi mới tính.
- **Trần cứng:**
  - Khoảng 85% FP là cháy gần đó.
  - 64% số đám cháy chỉ có 1 điểm VIIRS.
  - Nhãn phụ thuộc mây.
  - Với nhãn chấm theo ô-ngày nghiêm ngặt, precision ở khung 24h khó vượt xa 0.3–0.35 nếu không đổi định nghĩa nhãn hoặc cách đo.
- Nhóm **cô lập** (5% số đám cháy) và **ba vùng đồng bằng / Đông Nam Bộ** rất khó cải thiện bằng dữ liệu khí tượng. Muốn tiến thì cần dữ liệu về con người hoặc nông nghiệp, hoặc chấp nhận rằng đó là giới hạn.

## 7. Chi phí dự kiến

| Giai đoạn | Nơi chạy | Ước tính |
|---|---|---|
| 1a–1d | CPU máy | vài giờ |
| 2a ERA5 u/v và swvl2/3 | CDS (cần tài khoản), tải trên máy | một vài ngày chờ hàng đợi CDS, khoảng vài GB |
| 2a/2c Open-Meteo 64 ô | CPU máy | khoảng 2 giờ (đã có script 06) |
| 2b MODIS qua Planetary Computer | máy hoặc Modal CPU | vài giờ I/O |
| 3 ablation | **1 phiên Modal CPU** | khoảng 15–25 phút, khoảng $3–5 |
| 4.1–4.3 | 1 phiên Modal | khoảng $3–6 |
| 4.4 mạng nơ-ron | Modal GPU | chỉ khi còn credit |

---

## 8. Bổ sung 23/12: yêu cầu "mỗi vụ cháy mới phải có ít nhất 1 ô quanh nó được cảnh báo"

Script và kết quả:

| Loại | Đường dẫn |
|---|---|
| Script | `11_g010_fresh_event_coverage.py`, `11b_g010_fresh_coverage_curve.py` |
| Kết quả | `g010_v3_fresh_coverage*.json` |

Dữ liệu dùng là năm 2023 và 2024.

**Định nghĩa vụ cháy mới:** nhóm ô liền nhau có cháy trong cửa sổ dự báo, trong khi **cả ô đó lẫn 8 ô quanh nó không có lửa trong 7 ngày trước**. Trung bình có 7,9 vụ mới mỗi ngày ở khung 24h và 21,3 vụ ở khung 72h.

### 8.1 Hiện trạng v3: tiêu chí này đang trượt

| Khung | Ô cảnh báo/ngày | Vụ mới có ô cảnh báo trong 3×3 | Trong 5×5 | % cảnh báo rơi vào ô "sạch" |
|---|---|---|---|---|
| 24h | 81 | **18%** | 32% | 6,5% |
| 48h | 136 | 30% | 44% | 12% |
| 72h | 192 | 37% | 52% | 16,5% |

### 8.2 FP "cháy muộn" thực chất là bám theo lửa cũ

Ở khung 24h có 16.408 FP loại "cháy muộn". Trong số đó:
- 95% nằm ở ô đã cháy trong 30 ngày qua;
- 56% nằm ở ô đã cháy trong 3 ngày qua.

→ Những FP này **không chứng minh mô hình dự báo giỏi**. Mô hình chỉ đang giữ cảnh báo ở vùng đang có lửa. Nhận định ở mục 1.1 rằng "85% FP là suýt trúng" **phải đọc lại theo nghĩa này**: phần lớn cảnh báo đang bám theo lửa cũ.

### 8.3 Khi cảnh báo thêm ở ô "sạch", v3 xếp hạng tốt hơn hẳn các cách đơn giản

Bảng dưới đếm tỷ lệ vụ mới được phủ trong vùng 3×3 (khung 24h). Cảnh báo được chọn trong các ô sạch, hai ô được chọn không nằm sát nhau. Mỗi ô được chọn tương đương một **vùng chú ý 3×3**, khoảng 1.100 km².

| Số vùng chú ý/ngày | v3 | Nesterov (Kiểm lâm) | Tần suất cháy 365 ngày | Ngẫu nhiên |
|---|---|---|---|---|
| 10 | **0,21** | 0,05 | 0,08 | 0,05 |
| 20 | **0,34** | 0,10 | 0,14 | 0,10 |
| 40 | **0,52** | 0,17 | 0,26 | 0,19 |
| 80 | **0,72** | 0,29 | 0,44 | 0,35 |

- Nesterov kém hơn cả chọn ngẫu nhiên ở bài toán cháy mới.
- Từ 160 vùng trở lên thì các vùng phủ gần hết diện tích cả nước, nên chỉ số mất ý nghĩa.
- Khung 72h cho kết quả tương tự: v3 đạt 0,46 với 40 vùng và 0,67 với 80 vùng.

### 8.4 Đánh đổi khi giữ nguyên tổng số ô cảnh báo (24h, 81 ô/ngày)

Một phần số ô cảnh báo được dành riêng cho ô sạch, có giãn cách:

| Phần dành cho ô sạch | Phủ vụ mới 3×3 | Phủ 5×5 | Precision | Recall |
|---|---|---|---|---|
| 0% (v3) | 18% | 32% | 0,272 | 0,398 |
| 20% | 34% | 46% | 0,254 | 0,372 |
| 35% | 44% | 54% | 0,231 | 0,339 |
| 50% | 50% | 58% | 0,203 | 0,297 |

### 8.5 Thay đổi trong kế hoạch v4

Phần **"cháy mới"** được đưa lên ưu tiên số 1. Thay vì một danh sách cảnh báo duy nhất, đổi sang **hai tầng**:

1. **Tầng A, điểm nóng:** v3 như hiện tại, chủ yếu theo dõi các vùng đang hoặc vừa có lửa.
2. **Tầng B, vùng chú ý cháy mới:** N vùng 3×3 mỗi ngày đặt ở các ô sạch.
   - Dùng một **mô hình riêng**, train **chỉ trên các ô sạch**.
   - **Nhãn theo khối:** có cháy ở bất kỳ ô nào trong 3×3 trong cửa sổ dự báo. Nhãn này ít nhiễu vị trí hơn và đúng với yêu cầu.
   - Đặc trưng ưu tiên: nhiên liệu (NDVI, NDII, LST), con người và nông nghiệp, gió theo hướng, cùng tổng hợp các đặc trưng hiện có trên khối 3×3.
   - KPI: tỷ lệ vụ mới được phủ khi có 20, 40 hoặc 80 vùng mỗi ngày. So với cách xếp hạng bằng p của v3 bằng paired bootstrap theo ngày, trên 2023 và 2024.
   - Quy tắc chấp nhận: độ phủ ở N = 40 tăng với CI > 0 ở cả 24h và 72h.
