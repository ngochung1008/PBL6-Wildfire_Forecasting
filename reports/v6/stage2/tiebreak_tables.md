### Phá hoà xếp hạng bằng điểm thô (không khớp tham số nào; xác suất / ngưỡng / cảnh báo tại ngưỡng giữ nguyên)

| mô hình | PR val | PR test | ROC test | R̄ test | top 5 % test | K=52 R test | K=140 R test | K=293 R test |
|---|---|---|---|---|---|---|---|---|
| v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 0.237 | 0.205 | 0.904 | 31.5 | 37.8 | 19.7 | 37.8 | 56.3 |
| v5.0 + NWP phá hoà bằng điểm thô | 0.243 | 0.210 | 0.904 | 31.4 | 37.8 | 19.5 | 37.8 | 56.3 |
| v4.2 + NWP phục vụ | 0.240 | 0.206 | 0.904 | 31.6 | 37.9 | 19.9 | 37.9 | 56.3 |
| v4.2 + NWP phá hoà bằng điểm thô | 0.245 | 0.210 | 0.904 | 31.6 | 37.9 | 19.8 | 37.9 | 56.3 |
| X6_combo (thí nghiệm v6) | 0.252 | 0.218 | 0.908 | 32.0 | 38.5 | 20.0 | 38.5 | 57.0 |

CI 90 % (bootstrap khối 7 ngày, 100 lần):

| so sánh | ΔPR val | ΔPR test | ΔR̄ val (điểm) | ΔR̄ test (điểm) |
|---|---|---|---|---|
| v5.0 + NWP phá hoà bằng điểm thô − v5.0 + NWP phục vụ (isotonic, có đồng hạng) | +0.0057 [+0.0048; +0.0064] | +0.0051 [+0.0046; +0.0055] | -0.01 [-0.06; +0.06] | -0.07 [-0.10; -0.03] |
| X6_combo (thí nghiệm v6) − v5.0 + NWP phá hoà bằng điểm thô | +0.0088 [+0.0053; +0.0128] | +0.0084 [+0.0066; +0.0102] | +0.56 [+0.42; +0.76] | +0.56 [+0.46; +0.71] |

**Top 5 % theo vùng (%)** — phá hoà so với phục vụ:

| tập | mô hình | Tây Bắc (n=4652 test) | Đông Bắc (n=4608 test) | ĐB sông Hồng (n=167 test) | Bắc Trung Bộ (n=5307 test) | Nam Trung Bộ (n=7328 test) | Tây Nguyên (n=7461 test) | Đông Nam Bộ (n=1496 test) | ĐBSCL (n=819 test) |
|---|---|---|---|---|---|---|---|---|---|
| val | v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 49.0 | 24.4 | 18.9 | 28.7 | 43.6 | 42.3 | 6.1 | 17.3 |
| val | v5.0 + NWP phá hoà bằng điểm thô | 49.7 (+0.7) | 24.5 (+0.1) | 18.9 (+0.0) | 28.8 (+0.0) | 43.2 (-0.4) | 42.1 (-0.2) | 5.9 (-0.2) | 15.7 (-1.6) |
| val | X6_combo (thí nghiệm v6) | 51.6 (+2.6) | 24.9 (+0.5) | 10.8 (-8.1) | 28.9 (+0.1) | 45.2 (+1.7) | 43.3 (+1.0) | 4.0 (-2.1) | 8.7 (-8.6) |
| test | v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 46.1 | 27.3 | 17.4 | 33.3 | 45.1 | 44.1 | 10.3 | 12.5 |
| test | v5.0 + NWP phá hoà bằng điểm thô | 46.6 (+0.6) | 28.2 (+0.9) | 17.4 (+0.0) | 33.1 (-0.2) | 44.6 (-0.5) | 43.7 (-0.4) | 9.7 (-0.6) | 11.7 (-0.7) |
| test | X6_combo (thí nghiệm v6) | 48.7 (+2.6) | 27.6 (+0.3) | 7.8 (-9.6) | 32.6 (-0.6) | 47.2 (+2.1) | 45.0 (+0.9) | 7.2 (-3.1) | 7.4 (-5.0) |

**Kiểm lâm cùng diện tích (test)** — R / P (%), ô/ngày cần để bằng recall KL:

| | >=III | >=IV | V |
|---|---|---|---|
| Kiểm lâm (mô phỏng) | 53.8 / 3.5 · 750 ô | 40.2 / 4.1 · 480 ô | 28.6 / 5.0 · 279 ô |
| v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 81.9 / 5.4 · cần 267 ô | 69.5 / 7.1 · cần 155 ô | 53.6 / 9.4 · cần 91 ô |
| v5.0 + NWP phá hoà bằng điểm thô | 81.9 / 5.4 · cần 267 ô | 69.4 / 7.1 · cần 156 ô | 53.6 / 9.4 · cần 91 ô |

**D0 ở ngân sách cố định (test)**: (a) F1 · (b) R vụ dung sai · (b) P dung sai

| | K = 52 | K = 140 |
|---|---|---|
| v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 19.1 · 26.9 · 64.6 | 19.7 · 48.1 · 56.7 |
| v5.0 + NWP phá hoà bằng điểm thô | 19.0 · 26.9 · 64.4 | 19.6 · 48.1 · 56.6 |

**Vụ báo chí (nhóm chính)** — trung vị phân vị 3×3 · top 5 % · top 10 %:

| tập | n | v5.0 + NWP phục vụ (isotonic, có đồng hạng) | v5.0 + NWP phá hoà bằng điểm thô | v4.2 + NWP phục vụ | v4.2 + NWP phá hoà bằng điểm thô |
|---|---|---|---|---|---|
| val | 18 | 7.1 · 6 · 11 | 6.9 · 6 · 11 | 8.2 · 6 · 9 | 8.2 · 7 · 9 |
| test | 16 | 8.7 · 5 · 9 | 8.5 · 5 · 9 | 14.4 · 4 · 6 | 14.2 · 4 · 6 |