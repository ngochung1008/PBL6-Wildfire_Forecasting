# Đối chứng Thực nghiệm trên Các Vụ Cháy Rừng Thực tế Việt Nam (2000–2026)

- **Tổng hợp Catalog chuẩn (`2002–2026`):** `229` sự kiện (hợp nhất từ `fire_events_vietnam.json`, nguồn báo chí/Wikipedia/ReliefWeb và Global Fire Atlas `SHP_ignitions.zip`), trong đó `221` sự kiện nằm trong 460 ô lưới rừng.
- **Tập kiểm chứng giai đoạn OOT (`2023–2026`):** `52` sự kiện (`25` vụ từ báo chí/cơ quan nhà nước + `27` vụ cháy lớn GFA >= 150 ha).

## 1. Kết quả Đối chứng Thực nghiệm (`2023–2026`)

| Nhóm Sự kiện | Số vụ | GT Agreement (Exact / 3x3) | Event Detection Recall (Exact / 3x3) | Early Warning 72h Hit (Exact / 3x3) | Lead-Time TB (ngày) |
|---|---:|---:|---:|---:|---:|
| **Toàn bộ OOT (`2023–2026`)** | 52 | 100.0% / 100.0% | 80.77% / 96.15% | 94.23% / 98.08% | 3.0 ngày |
| **Vụ cháy Báo chí / VQG** | 25 | 100.0% / 100.0% | 64.0% / 96.0% | 92.0% / 100.0% | 3.0 ngày |
| **Cháy lớn GFA (>=150 ha)** | 27 | 100.0% / 100.0% | 96.3% / 96.3% | 96.3% / 96.3% | 3.0 ngày |

## 2. Chi tiết Các Vụ cháy Báo chí / Vườn Quốc gia Tiêu biểu (`2023–2026`)

| Sự kiện | Tỉnh | Thời gian | Grid ID | GT Khớp (3x3) | Phát hiện (3x3) | Cảnh báo sớm 72h | Lead-Time |
|---|---|---|---|---:|---:|---:|---:|
| Cháy rừng Chim Vàn Bắc Yên | Sơn La | 2024-02-19 → 2024-02-19 | `VN_025_2125_10450` | ✓ | ✓ (0.88) | ✓ (0.73) | 3d |
| VQG Hoàng Liên, tiểu khu 286 và 292a | Lào Cai | 2024-02-19 → 2024-02-22 | `VN_025_2225_10375` | ✓ | ✓ (0.79) | ✓ (0.92) | 3d |
| Đồi giáp Pa Cheo, Bản Qua, Phìn Ngan | Lào Cai | 2024-02-20 → 2024-02-21 | `VN_025_2250_10375` | ✓ | ✓ (0.79) | ✓ (0.86) | 3d |
| Bản Thúm Cáy | Sơn La | 2024-03-06 → 2024-03-06 | `VN_025_2150_10350` | ✓ | ✓ (0.94) | ✓ (1.00) | 3d |
| Cháy rừng Phúc Sơn Nghĩa Lộ | Yên Bái | 2024-03-06 → 2024-03-07 | `VN_025_2150_10450` | ✓ | ✓ (0.94) | ✓ (1.00) | 3d |
| Cháy rừng Đam B'ri Bảo Lộc | Lâm Đồng | 2024-03-12 → 2024-03-12 | `VN_025_1150_10775` | ✓ | ✓ (0.37) | ✓ (0.65) | 3d |
| Giáp ranh Lao Chải và Chế Tạo | Yên Bái | 2024-03-25 → 2024-03-26 | `VN_025_2175_10450` | ✓ | ✓ (0.66) | ✓ (0.79) | 3d |
| Cháy rừng trồng và thảm cỏ Đăk Tô | Kon Tum | 2024-04-14 → 2024-04-15 | `VN_025_1475_10775` | ✓ | ✓ (0.87) | ✓ (0.86) | 3d |
| Cháy rừng khu vực giáp ranh Đắk Lắk - Phú Yên | Đắk Lắk | 2024-04-20 → 2024-04-22 | `VN_025_1275_10875` | ✓ | ✓ (0.56) | ✓ (0.92) | 3d |
| Lan sang Nam Thái, Nam Đàn | Nghệ An | 2024-04-30 → 2024-05-01 | `VN_025_1875_10525` | ✓ | ✓ (0.84) | ✓ (0.47) | 3d |
| Cháy rừng Ninh Sơn Ninh Hòa | Khánh Hòa | 2024-05-07 → 2024-05-08 | `VN_025_1275_10925` | ✓ | ✓ (0.37) | ✓ (0.49) | 3d |
| Cháy rừng | Lạng Sơn | 2025-03-01 → 2025-04-16 | `VN_025_2175_10650` | ✓ | ✓ (0.89) | ✓ (0.23) | 3d |
| Cháy rừng thông khu vực Đèo Prenn / Lâm Viên - Đà Lạt | Lâm Đồng | 2025-03-15 → 2025-03-16 | `VN_025_1200_10850` | ✓ | ✓ (0.56) | ✓ (0.57) | 3d |
| Cháy rừng Hoàng Khai Yên Sơn | Tuyên Quang | 2025-03-25 → 2025-03-31 | `VN_025_2175_10525` | ✓ | ✓ (0.46) | ✓ (0.73) | 3d |
| Cháy rừng Đại Yên Hạ Long | Quảng Ninh | 2025-04-12 → 2025-04-13 | `VN_025_2100_10725` | ✓ | ✗ (0.03) | ✓ (0.42) | 3d |
| 18 vụ trong 3 ngày 12, 14, 15/4 | Bắc Giang | 2025-04-12 → 2025-04-15 | `VN_025_2125_10650` | ✓ | ✓ (0.89) | ✓ (0.42) | 3d |
| Dãy Huyền Đinh, thôn Giáp Sơn | Bắc Giang | 2025-04-12 → 2025-04-13 | `VN_025_2150_10650` | ✓ | ✓ (0.56) | ✓ (0.42) | 3d |
| Khe Mú, tiểu khu 291 | Quảng Ninh | 2025-04-12 → 2025-04-13 | `VN_025_2150_10750` | ✓ | ✓ (0.46) | ✓ (0.47) | 3d |
| Khu bảo tồn Khe Rỗ | Bắc Giang | 2025-04-12 → 2025-04-13 | `VN_025_2175_10650` | ✓ | ✓ (0.56) | ✓ (0.42) | 3d |
| Cháy rừng Na Sầm Văn Lãng | Lạng Sơn | 2025-04-14 → 2025-04-14 | `VN_025_2200_10650` | ✓ | ✓ (0.63) | ✓ (0.49) | 3d |
| Núi Ngang | Vĩnh Phúc | 2025-04-15 → 2025-04-16 | `VN_025_2125_10550` | ✓ | ✓ (0.10) | ✓ (0.28) | 3d |
| Xóm Nà Pằn | Cao Bằng | 2025-04-15 → 2025-04-15 | `VN_025_2300_10575` | ✓ | ✓ (0.73) | ✓ (0.63) | 3d |
| Gần khu Tam Chúc | Hà Nam | 2025-04-16 → 2025-04-16 | `VN_025_2050_10575` | ✓ | ✓ (0.46) | ✓ (0.47) | 3d |
| Cháy rừng  Yên Thủy | Hòa Bình | 2025-04-16 → 2025-04-16 | `VN_025_2075_10525` | ✓ | ✓ (0.46) | ✓ (0.53) | 3d |
| Thôn Quyết Thắng | Quảng Trị | 2026-07-18 → 2026-07-19 | `VN_025_1775_10650` | ✓ | ✓ (0.46) | ✓ (0.19) | 3d |
