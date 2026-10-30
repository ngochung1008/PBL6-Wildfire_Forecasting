import pandas as pd
from pathlib import Path

parquet_path = Path("data/processed/wildfire_verified_dataset_2023_2025.parquet")

# 1. Kiểm tra file có tồn tại thật trên ổ đĩa không
if not parquet_path.exists():
    print("❌ FILE KHÔNG TỒN TẠI! Báo cáo vừa rồi là AI tự bịa số.")
    exit()

print(f"✅ Tìm thấy file! Dung lượng thực tế: {parquet_path.stat().st_size / (1024*1024):.2f} MB")

# 2. Đọc trực tiếp dữ liệu từ Parquet
df = pd.read_parquet(parquet_path)
print(f"Tổng số dòng thực tế: {len(df):,}")
print(f"Số cột thực tế: {len(df.columns)}")

# 3. Kiểm tra phân bố nhãn
if "fire_occurred" in df.columns:
    label_counts = df["fire_occurred"].value_counts().to_dict()
    print("Phân bố nhãn thực tế:", label_counts)
else:
    print("❌ Không có cột nhãn 'fire_occurred'!")

# 4. Kiểm tra xem các biến thời tiết có bị NaN hoặc bị gán số ảo không
weather_cols = [c for c in ["t2m_mean_c", "wind_speed_mean_ms", "precip_24h_mm", "fwi"] if c in df.columns]
print("\nKiểm tra giá trị thống kê thời tiết:")
print(df[weather_cols].describe().T[["min", "mean", "max"]])

# 5. In 2 dòng ngẫu nhiên để xem dữ liệu sống
print("\nMẫu 2 dòng dữ liệu đầu tiên:")
print(df[["grid_id", "forest_ratio", "fire_occurred"] + weather_cols].head(2))