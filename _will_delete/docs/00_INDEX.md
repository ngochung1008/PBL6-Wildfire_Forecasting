# Danh mục Tài liệu Hệ thống (`docs/00_INDEX.md`)

Lộ trình đọc tài liệu từ tổng quan kiến trúc đến triển khai thương mại:

1. **`01_architecture_overview/` — Tổng quan Kiến trúc & Luồng Dữ liệu**
   - [architecture_overview.md](01_architecture_overview/architecture_overview.md) — Kiến trúc SaaS B2B, luồng dữ liệu 10 phút & hằng ngày.
   - [implementation_plan.md](01_architecture_overview/implementation_plan.md) — Kế hoạch triển khai gốc.
2. **`02_data_and_features/` — Đặc tả Dữ liệu & Kỹ thuật Tạo Đặc trưng**
   - [DATA_GUIDE.md](02_data_and_features/DATA_GUIDE.md) — Hướng dẫn nguồn dữ liệu vệ tinh & khí tượng.
   - [LABELING_GUIDE.md](02_data_and_features/LABELING_GUIDE.md) — Quy trình gán nhãn giao cắt 3 điều kiện.
   - [FEATURE_EVALUATION.md](02_data_and_features/FEATURE_EVALUATION.md) & [FEATURE_SELECTION.md](02_data_and_features/FEATURE_SELECTION.md) — Đánh giá & chọn lọc đặc trưng.
3. **`03_models_and_theory/` — Lý thuyết 4 Nhánh Nhận diện & Meta-Fusion**
   - [multimodal_ensemble_theory.md](03_models_and_theory/multimodal_ensemble_theory.md) — Tổng quan lý thuyết 4 nhánh (8 mô hình) + Tầng hợp nhất.
4. **`04_evaluation_and_benchmarks/` — Báo cáo Thực nghiệm & Chỉ số Đánh giá**
   - [benchmarks_summary.md](04_evaluation_and_benchmarks/benchmarks_summary.md) — Kết quả Test Out-of-Time 2025 & phân tích lỗi.
   - [feature_selection.html](04_evaluation_and_benchmarks/feature_selection.html) — Báo cáo trực quan chọn lọc đặc trưng.
5. **`05_commercial_deployment/` — Vận hành Thương mại & Hạ tầng Docker**
   - [deployment_guide.md](05_commercial_deployment/deployment_guide.md) — Hướng dẫn chạy FastAPI, Workers, PostGIS, Redis & Docker Compose.
