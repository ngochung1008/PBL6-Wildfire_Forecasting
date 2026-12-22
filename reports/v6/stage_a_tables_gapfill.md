# Chặng A: bảng độ phủ (tự sinh bởi scripts/press_events_extract.py)

Sinh lúc 2026-12-22T17:56:25. Crawler: {'A': 197, 'B': 724, 'total': 921, 'of': 1680}. Google News: {'articles': 3610, 'relevant': 158, 'with_province': 72, 'events': 51}.

## Split × vùng (vụ báo chí đã khử trùng)

| split             | region       |   press_events |   geo_le_district |   sat_detected |   sat_missed |   train_candidates |
|:------------------|:-------------|---------------:|------------------:|---------------:|-------------:|-------------------:|
| archive_2000_2011 | Bắc Trung Bộ |              1 |                 1 |              0 |            1 |                  0 |
| archive_2000_2011 | Nam Trung Bộ |              1 |                 1 |              0 |            0 |                  0 |
| archive_2000_2011 | Tây Bắc      |              1 |                 1 |              1 |            0 |                  0 |
| archive_2000_2011 | Tây Nguyên   |              3 |                 3 |              2 |            1 |                  0 |
| archive_2000_2011 | ĐBSCL        |              6 |                 6 |              3 |            1 |                  0 |
| archive_2000_2011 | Đông Bắc     |              2 |                 2 |              1 |            1 |                  0 |
| test_2025plus     | Bắc Trung Bộ |              8 |                 8 |              3 |            5 |                  0 |
| test_2025plus     | Nam Trung Bộ |              2 |                 1 |              1 |            0 |                  0 |
| test_2025plus     | Tây Bắc      |              1 |                 1 |              0 |            1 |                  0 |
| test_2025plus     | Tây Nguyên   |              1 |                 1 |              1 |            0 |                  0 |
| test_2025plus     | ĐB sông Hồng |              2 |                 2 |              1 |            1 |                  0 |
| test_2025plus     | ĐBSCL        |              1 |                 1 |              1 |            0 |                  0 |
| test_2025plus     | Đông Bắc     |             10 |                10 |              5 |            5 |                  0 |
| train_le2023      | Bắc Trung Bộ |             15 |                 8 |              4 |            4 |                  7 |
| train_le2023      | Nam Trung Bộ |             14 |                 9 |              5 |            4 |                  4 |
| train_le2023      | Tây Bắc      |              4 |                 3 |              1 |            1 |                  2 |
| train_le2023      | Tây Nguyên   |              8 |                 7 |              6 |            1 |                  4 |
| train_le2023      | ĐB sông Hồng |             17 |                14 |              5 |            9 |                  4 |
| train_le2023      | ĐBSCL        |             10 |                 6 |              3 |            3 |                  2 |
| train_le2023      | Đông Bắc     |              7 |                 7 |              6 |            1 |                  5 |
| train_le2023      | Đông Nam Bộ  |              7 |                 7 |              1 |            5 |                  0 |
| val_2024          | Bắc Trung Bộ |              1 |                 1 |              1 |            0 |                  0 |
| val_2024          | Nam Trung Bộ |              2 |                 2 |              2 |            0 |                  0 |
| val_2024          | Tây Bắc      |              2 |                 2 |              2 |            0 |                  0 |
| val_2024          | Tây Nguyên   |              3 |                 3 |              2 |            1 |                  0 |
| val_2024          | ĐB sông Hồng |              1 |                 1 |              1 |            0 |                  0 |
| val_2024          | ĐBSCL        |              3 |                 3 |              2 |            1 |                  0 |
| val_2024          | Đông Bắc     |              9 |                 9 |              6 |            3 |                  0 |

## Theo năm

|   year |   press_events |   geo_le_district |   sat_detected |   sat_missed |   train_candidates |
|-------:|---------------:|------------------:|---------------:|-------------:|-------------------:|
|   2002 |              2 |                 2 |              0 |            1 |                  0 |
|   2005 |              2 |                 2 |              2 |            0 |                  0 |
|   2007 |              1 |                 1 |              0 |            1 |                  0 |
|   2010 |              7 |                 7 |              4 |            2 |                  0 |
|   2011 |              2 |                 2 |              1 |            0 |                  0 |
|   2012 |              2 |                 2 |              1 |            1 |                  1 |
|   2013 |              1 |                 1 |              1 |            0 |                  0 |
|   2014 |              2 |                 2 |              2 |            0 |                  1 |
|   2015 |              4 |                 3 |              3 |            0 |                  0 |
|   2016 |             11 |                11 |              3 |            6 |                  3 |
|   2017 |              4 |                 3 |              1 |            2 |                  2 |
|   2018 |              4 |                 3 |              3 |            0 |                  2 |
|   2019 |             12 |                 6 |              3 |            3 |                  6 |
|   2020 |             10 |                 6 |              4 |            2 |                  3 |
|   2021 |             12 |                 9 |              5 |            4 |                  4 |
|   2022 |             11 |                 8 |              3 |            5 |                  3 |
|   2023 |              9 |                 7 |              2 |            5 |                  3 |
|   2024 |             21 |                21 |             16 |            5 |                  0 |
|   2025 |             17 |                17 |              8 |            9 |                  0 |
|   2026 |              8 |                 7 |              4 |            3 |                  0 |

## Theo tháng: {'01': 8, '02': 13, '03': 26, '04': 26, '05': 12, '06': 17, '07': 15, '08': 9, '09': 2, '10': 3, '11': 2, '12': 9}

HTTP seed 50 vụ: {200.0: 73} · HTTP link báo chí trong catalog cũ: {200.0: 25, 404.0: 7, 403.0: 4, nan: 4, 429.0: 2, 202.0: 1}

## Ghi nhận hindcast có sẵn (test 2025+, KHÔNG dùng để chọn)

| event_id              | fire_date   | place                                                                   | file                               | as_of      | target     |   target_minus_fire_days |   cell_rank |   cell_top_pct |   best_rank_3x3 |   best_top_pct_3x3 |   cell_p_fire |   n_cells |
|:----------------------|:------------|:------------------------------------------------------------------------|:-----------------------------------|:-----------|:-----------|-------------------------:|------------:|---------------:|----------------:|-------------------:|--------------:|----------:|
| WEB_2025_DA_LAT_PRENN | 2025-03-15  | Cháy rừng thông khu vực Đèo Prenn / Lâm Viên - Đà Lạt                   | hindcast_2025-03-14_2025-03-15.csv | 2025-03-14 | 2025-03-15 |                        0 |         399 |           14.3 |             246 |                8.8 |     0.088052  |      2793 |
| G50_46                | 2026-06-21  | Xóm 3, xã Thiên Nhẫn (nguy cơ lan sang xã Vạn An)                       | hindcast_2026-06-21_2026-06-22.csv | 2026-06-21 | 2026-06-22 |                        1 |         223 |            8   |             155 |                5.5 |     0.0286745 |      2793 |
| G50_47                | 2026-06-24  | Đồi 174, tổ dân phố Hữu Lại/Hữu Nhân, phường Hải Bình (TX. Nghi Sơn cũ) | hindcast_2026-06-21_2026-06-22.csv | 2026-06-21 | 2026-06-22 |                       -2 |         nan |          nan   |            1066 |               38.2 |   nan         |      2793 |
| G50_46                | 2026-06-21  | Xóm 3, xã Thiên Nhẫn (nguy cơ lan sang xã Vạn An)                       | hindcast_2026-06-21_2026-06-23.csv | 2026-06-21 | 2026-06-23 |                        2 |         235 |            8.4 |             172 |                6.2 |     0.030084  |      2793 |
| G50_47                | 2026-06-24  | Đồi 174, tổ dân phố Hữu Lại/Hữu Nhân, phường Hải Bình (TX. Nghi Sơn cũ) | hindcast_2026-06-21_2026-06-23.csv | 2026-06-21 | 2026-06-23 |                       -1 |         nan |          nan   |            1000 |               35.8 |   nan         |      2793 |
