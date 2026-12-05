# Bước 4 (`05_multimodal_fusion`): Crawl & Đối chứng Thực nghiệm trên Vụ cháy Rừng Thật Việt Nam (`2000–2026`)

## Mục tiêu
1. Hợp nhất dữ liệu sự kiện cháy rừng thật tại Việt Nam (`2000–2026`) từ 3 nguồn:
   - Tệp sự kiện báo chí/nhà nước `fire_events_vietnam.json`
   - Các sự kiện lịch sử từ nguồn mở / Wikipedia / ReliefWeb / báo chí (U Minh Thượng 2002, U Minh Hạ 2002, Hoàng Liên Sơn 2010/2012, Tây Nguyên 2016, Hà Tĩnh 2019, Tràm Chim 2024, Đăk Tô 2024, Đà Lạt 2025...)
   - Các vụ cháy rừng lớn xác thực bởi Global Fire Atlas (`SHP_ignitions.zip`, `>= 150 ha`).
2. Chạy **Empirical Backtesting** bằng các trọng số đóng băng (`01`, `03`, `04`, `05_multimodal_fusion`) trên giai đoạn `2023–2026` để đo `Ground-Truth Label Agreement Rate`, `Real-World Event Detection Recall` và `Early Warning Lead-Time Hit Rate (24h–72h)`.

## Cách chạy
```bash
python ml_pipeline/05_multimodal_fusion/04_crawl_and_verify_real_vn_fires.py
```

## Đầu ra
- `data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.json` & `.parquet`
- `reports/REAL_VN_FIRE_BACKTEST_2000_2026.json` & `.md`
