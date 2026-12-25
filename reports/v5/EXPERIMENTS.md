# Thí nghiệm v5 — kết quả

Tầm dự báo chấm điểm: 1 ngày. Val = 2024 (dùng để CHỌN). Test = 2025-01-01 → 2026-12-10 (chỉ BÁO CÁO, không dùng để chọn).
Mỗi thí nghiệm huấn luyện tầm 1–3 ngày, cùng cấu hình LightGBM 'regularised', hiệu chỉnh isotonic trên 2024.

## 1. Xếp hạng (không phụ thuộc ngưỡng)

| Thí nghiệm | Mô tả | Val PR-AUC | Val PR-AUC cháy mới | Test PR-AUC | Test PR-AUC cháy mới | Test bắt top 5% | Test top 5% cháy mới | % gain lịch sử cháy |
|---|---|---|---|---|---|---|---|---|
| E0_base | v4.2 tái lập (153→143 đặc trưng v4, nhãn gốc) | 0.2343 | 0.1457 | 0.1929 | 0.1164 | 37.6% | 26.6% | 78.2% |
| E1_regw | v4 + trọng số mẫu dương theo vùng (alpha 0,5) | 0.2323 | 0.1424 | 0.1914 | 0.1136 | 37.1% | 25.9% | 73.2% |
| E2_regfeat | v4 + 10 đặc trưng hoạt động cháy cấp vùng | 0.2341 | 0.1453 | 0.1920 | 0.1160 | 37.6% | 26.6% | 79.7% |
| E3_cond | mô hình 'điều kiện': bỏ toàn bộ lịch sử cháy | 0.1855 | 0.1182 | 0.1376 | 0.0859 | 32.3% | 25.7% | 0.0% |
| E4_extlabel | v5 + nhãn mở rộng (mọi vệ tinh VIIRS, rừng + cây bụi); chấm trên nhãn gốc | 0.2146 | 0.1330 | 0.1740 | 0.1052 | 36.5% | 25.3% | 87.8% |
| **E5_v5_regw** | v5 + trọng số vùng | 0.2321 | 0.1434 | 0.1929 | 0.1153 | 37.2% | 25.9% | 75.2% |
| S_E0_base+E3_cond | trộn logit (stacking) S_E0_base+E3_cond | 0.2348 | 0.1461 | 0.1945 | 0.1173 | 37.7% | 26.5% | — |
| S_E2_regfeat+E3_cond | trộn logit (stacking) S_E2_regfeat+E3_cond | 0.2352 | 0.1458 | 0.1935 | 0.1169 | 37.6% | 26.4% | — |

## 2. Phát cảnh báo (cùng mô hình, 3 cách đặt ngưỡng)

| Thí nghiệm | Cách | Tập | Cảnh báo/ngày | Precision | Recall | F1 | Recall cháy mới | Recall Đông Bắc | Recall Bắc Trung Bộ |
|---|---|---|---|---|---|---|---|---|---|
| E0_base | ngưỡng toàn quốc | val | 68.0 | 0.272 | 0.337 | 0.301 | 0.197 | 0.073 | 0.128 |
| E0_base | ngưỡng toàn quốc | test | 46.7 | 0.263 | 0.249 | 0.256 | 0.136 | 0.067 | 0.100 |
| E0_base | ngưỡng theo vùng | val | 98.5 | 0.220 | 0.394 | 0.282 | 0.253 | 0.282 | 0.301 |
| E0_base | ngưỡng theo vùng | test | 76.6 | 0.213 | 0.332 | 0.260 | 0.200 | 0.278 | 0.308 |
| E0_base | chia diện tích theo vùng | val | 68.0 | 0.261 | 0.323 | 0.289 | 0.185 | 0.146 | 0.180 |
| E0_base | chia diện tích theo vùng | test | 46.7 | 0.246 | 0.234 | 0.240 | 0.122 | 0.118 | 0.136 |
| E1_regw | ngưỡng toàn quốc | val | 72.1 | 0.265 | 0.348 | 0.301 | 0.204 | 0.173 | 0.175 |
| E1_regw | ngưỡng toàn quốc | test | 50.6 | 0.256 | 0.263 | 0.259 | 0.143 | 0.160 | 0.167 |
| E1_regw | ngưỡng theo vùng | val | 88.3 | 0.231 | 0.371 | 0.285 | 0.230 | 0.227 | 0.252 |
| E1_regw | ngưỡng theo vùng | test | 66.6 | 0.224 | 0.303 | 0.258 | 0.175 | 0.213 | 0.256 |
| E1_regw | chia diện tích theo vùng | val | 72.1 | 0.251 | 0.329 | 0.285 | 0.191 | 0.213 | 0.206 |
| E1_regw | chia diện tích theo vùng | test | 50.6 | 0.236 | 0.243 | 0.239 | 0.127 | 0.178 | 0.173 |
| E2_regfeat | ngưỡng toàn quốc | val | 72.1 | 0.266 | 0.349 | 0.302 | 0.209 | 0.086 | 0.136 |
| E2_regfeat | ngưỡng toàn quốc | test | 48.9 | 0.256 | 0.255 | 0.255 | 0.142 | 0.065 | 0.102 |
| E2_regfeat | ngưỡng theo vùng | val | 95.1 | 0.223 | 0.385 | 0.282 | 0.248 | 0.256 | 0.314 |
| E2_regfeat | ngưỡng theo vùng | test | 71.9 | 0.217 | 0.318 | 0.258 | 0.189 | 0.245 | 0.303 |
| E2_regfeat | chia diện tích theo vùng | val | 72.1 | 0.254 | 0.334 | 0.289 | 0.193 | 0.144 | 0.187 |
| E2_regfeat | chia diện tích theo vùng | test | 48.9 | 0.241 | 0.240 | 0.240 | 0.128 | 0.120 | 0.140 |
| E3_cond | ngưỡng toàn quốc | val | 76.9 | 0.228 | 0.320 | 0.266 | 0.217 | 0.010 | 0.086 |
| E3_cond | ngưỡng toàn quốc | test | 55.8 | 0.193 | 0.220 | 0.206 | 0.149 | 0.002 | 0.054 |
| E3_cond | ngưỡng theo vùng | val | 107.7 | 0.183 | 0.358 | 0.242 | 0.267 | 0.245 | 0.224 |
| E3_cond | ngưỡng theo vùng | test | 73.6 | 0.168 | 0.252 | 0.202 | 0.177 | 0.143 | 0.170 |
| E3_cond | chia diện tích theo vùng | val | 76.9 | 0.216 | 0.303 | 0.252 | 0.207 | 0.095 | 0.154 |
| E3_cond | chia diện tích theo vùng | test | 55.8 | 0.183 | 0.208 | 0.195 | 0.142 | 0.054 | 0.100 |
| E4_extlabel | ngưỡng toàn quốc | val | 69.6 | 0.258 | 0.327 | 0.288 | 0.189 | 0.026 | 0.083 |
| E4_extlabel | ngưỡng toàn quốc | test | 48.7 | 0.244 | 0.242 | 0.243 | 0.132 | 0.032 | 0.049 |
| E4_extlabel | ngưỡng theo vùng | val | 88.1 | 0.225 | 0.361 | 0.277 | 0.214 | 0.282 | 0.191 |
| E4_extlabel | ngưỡng theo vùng | test | 70.8 | 0.211 | 0.305 | 0.249 | 0.170 | 0.324 | 0.193 |
| E4_extlabel | chia diện tích theo vùng | val | 69.6 | 0.245 | 0.311 | 0.274 | 0.173 | 0.096 | 0.152 |
| E4_extlabel | chia diện tích theo vùng | test | 48.7 | 0.231 | 0.229 | 0.230 | 0.119 | 0.099 | 0.108 |
| E5_v5_regw | ngưỡng toàn quốc | val | 70.1 | 0.269 | 0.344 | 0.302 | 0.199 | 0.171 | 0.177 |
| E5_v5_regw | ngưỡng toàn quốc | test | 47.6 | 0.263 | 0.255 | 0.259 | 0.135 | 0.159 | 0.158 |
| E5_v5_regw | ngưỡng theo vùng | val | 94.1 | 0.224 | 0.384 | 0.283 | 0.245 | 0.253 | 0.271 |
| E5_v5_regw | ngưỡng theo vùng | test | 70.6 | 0.221 | 0.318 | 0.261 | 0.187 | 0.239 | 0.265 |
| E5_v5_regw | chia diện tích theo vùng | val | 70.1 | 0.252 | 0.322 | 0.283 | 0.183 | 0.210 | 0.201 |
| E5_v5_regw | chia diện tích theo vùng | test | 47.6 | 0.238 | 0.231 | 0.234 | 0.117 | 0.177 | 0.159 |
| S_E0_base+E3_cond | ngưỡng toàn quốc | val | 67.6 | 0.273 | 0.337 | 0.302 | 0.194 | 0.080 | 0.135 |
| S_E0_base+E3_cond | ngưỡng toàn quốc | test | 46.8 | 0.265 | 0.252 | 0.258 | 0.135 | 0.077 | 0.109 |
| S_E0_base+E3_cond | ngưỡng theo vùng | val | 92.2 | 0.228 | 0.384 | 0.286 | 0.240 | 0.257 | 0.248 |
| S_E0_base+E3_cond | ngưỡng theo vùng | test | 71.4 | 0.222 | 0.322 | 0.263 | 0.188 | 0.252 | 0.250 |
| S_E0_base+E3_cond | chia diện tích theo vùng | val | 67.6 | 0.261 | 0.322 | 0.288 | 0.181 | 0.149 | 0.182 |
| S_E0_base+E3_cond | chia diện tích theo vùng | test | 46.8 | 0.247 | 0.235 | 0.241 | 0.121 | 0.125 | 0.141 |
| S_E2_regfeat+E3_cond | ngưỡng toàn quốc | val | 61.2 | 0.287 | 0.320 | 0.303 | 0.180 | 0.073 | 0.119 |
| S_E2_regfeat+E3_cond | ngưỡng toàn quốc | test | 40.6 | 0.276 | 0.228 | 0.250 | 0.118 | 0.057 | 0.086 |
| S_E2_regfeat+E3_cond | ngưỡng theo vùng | val | 88.8 | 0.233 | 0.377 | 0.288 | 0.234 | 0.251 | 0.273 |
| S_E2_regfeat+E3_cond | ngưỡng theo vùng | test | 66.8 | 0.227 | 0.308 | 0.261 | 0.178 | 0.243 | 0.262 |
| S_E2_regfeat+E3_cond | chia diện tích theo vùng | val | 61.2 | 0.270 | 0.301 | 0.285 | 0.165 | 0.129 | 0.169 |
| S_E2_regfeat+E3_cond | chia diện tích theo vùng | test | 40.6 | 0.255 | 0.211 | 0.231 | 0.104 | 0.105 | 0.120 |

## 3. Theo vùng — PR-AUC test của mô hình được chọn so với E0 (v4.2 tái lập)

| Vùng | E0_base | E5_v5_regw |
|---|---|---|
| Tây Bắc | 0.3088 | 0.3109 |
| Đông Bắc | 0.1361 | 0.1398 |
| ĐB sông Hồng | 0.0344 | 0.0341 |
| Bắc Trung Bộ | 0.1290 | 0.1281 |
| Nam Trung Bộ | 0.1840 | 0.1825 |
| Tây Nguyên | 0.2487 | 0.2486 |
| Đông Nam Bộ | 0.0380 | 0.0387 |
| ĐBSCL | 0.0644 | 0.0636 |

## 4. Lựa chọn (theo val 2024)

- Mô hình: **E5_v5_regw** — v5 + trọng số vùng (val PR-AUC 0.2321).
- Cách phát cảnh báo: **ngưỡng toàn quốc** (val F1 0.302, precision 0.269; E0 val F1 0.301, precision 0.272; recall val Đông Bắc 0.171 so với E0 0.073, Bắc Trung Bộ 0.177 so với E0 0.128).
- Các cặp đạt điều kiện: E5_v5_regw/national (miền Bắc 0.174), E0_base/national (miền Bắc 0.101).

Quy tắc chọn (chỉ dùng số val 2024; test chỉ để báo cáo). Mục tiêu v5 là bắt thêm cháy ở miền Bắc mà KHÔNG làm
cảnh báo kém tin cậy hơn, nên xét mọi cặp (mô hình, cách phát cảnh báo):
- loại nếu precision val < 98% precision val của E0 (v4.2 tái lập, ngưỡng toàn quốc);
- loại nếu F1 val thấp hơn F1 val của E0 quá 0,002;
- loại mô hình trộn (stacking) nếu PR-AUC val không hơn thành phần chính quá 0,002 (phải phục vụ 2 mô hình mà không đáng);
- trong số còn lại, chọn recall val trung bình của Đông Bắc và Bắc Trung Bộ cao nhất.
Quy tắc này được đặt SAU khi xem kết quả thí nghiệm (số test được in cùng lúc), nhưng chỉ áp trên số val.

Trên test (chỉ báo cáo):
- E5_v5_regw · ngưỡng toàn quốc: 47.6 cảnh báo/ngày, precision 0.263, recall 0.255, recall cháy mới 0.135, Đông Bắc 0.159, Bắc Trung Bộ 0.158.
- E0 (v4.2 tái lập) · toàn quốc: 46.7 cảnh báo/ngày, precision 0.263, recall 0.249, recall cháy mới 0.136, Đông Bắc 0.067, Bắc Trung Bộ 0.100.

Ghi chú: thí nghiệm dùng mô hình không có dự báo thời tiết (fire_core). Bản phát hành huấn luyện đủ tầm 1–90 ngày,
thêm fire_nwp, rồi kiểm tra tiêu chí chấp nhận (PR-AUC tầm 1 có NWP ≥ 0,207; bắt ≥ 80,6% ở cùng diện tích Kiểm lâm ≥ III;
precision ≥ 0,249; recall miền Bắc / cháy mới / vụ báo chí tốt hơn v4.2).
