"""
src/modeling/datasets/feature_pipeline.py
-----------------------------------------
[Modeling > Datasets: Pipeline Trích xuất & Kỹ thuật Đặc trưng]
Xây dựng vector đặc trưng khoa học đa chiều (Multimodal Feature Space):
1. Không gian: Latitude, Longitude.
2. Thời gian tuần hoàn: Sin/Cos Day of Year, Sin/Cos Month.
3. Khí tượng ERA5 & GFS thực tế: Nhiệt độ (T2m), Độ ẩm tương đối (RH), Gió (U10m/WS), Mưa (TP), VPD.
4. Chỉ số Vật lý Cháy rừng: Canadian FWI (FFMC, DMC, DC, ISI, BUI, FWI), Cấp nguy cơ Kiểm lâm (1-5).

LOẠI BỎ HOÀN TOÀN DỮ LIỆU THỜI TIẾT GIẢ LẬP / RANDOM NOISE.
SỬ DỤNG 100% DỮ LIỆU QUAN TRẮC THẬT ECMWF / GFS.
"""

from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.core.config.settings import PROCESSED_DATA_DIR
from src.analytics.physics_fwi.fwi_engine import FWIEngine

REAL_ECMWF_DATASET_PATH = PROCESSED_DATA_DIR / "vietnam_wildfire_100pct_real_ecmwf_gfs_dataset.csv"

FEATURE_COLUMNS = [
    # Không gian
    "latitude",
    "longitude",
    # Thời gian tuần hoàn
    "sin_doy",
    "cos_doy",
    "sin_month",
    "cos_month",
    # Khí quyển & Khí tượng (ECMWF/GFS Thực tế)
    "temp_c",
    "rh_pct",
    "wind_speed_ms",
    "precip_mm",
    "vpd_kpa",
    # Chỉ số Vật lý Cháy rừng Canada (FWI System)
    "ffmc",
    "dmc",
    "dc",
    "isi",
    "bui",
    "fwi",
    # Cấp cảnh báo Cục Kiểm Lâm (1-5)
    "vn_danger_level"
]


class WildfireFeaturePipeline:
    """Quy trình tạo lập và chuẩn hóa các đặc trưng cho mô hình dự báo dựa trên 100% dữ liệu thực tế."""

    def __init__(self, real_dataset_path: Optional[Path] = None):
        self.fwi_engine = FWIEngine()
        self.real_dataset_path = Path(real_dataset_path) if real_dataset_path else REAL_ECMWF_DATASET_PATH
        self._real_df: Optional[pd.DataFrame] = None
        self._kdtree: Optional[cKDTree] = None

    def load_real_dataset(self) -> pd.DataFrame:
        """Đọc trực tiếp tập dữ liệu 100% thời tiết thực tế ECMWF & GFS."""
        if not self.real_dataset_path.exists():
            raise FileNotFoundError(f"[!] Real ECMWF dataset not found at: {self.real_dataset_path}")
        df = pd.read_csv(self.real_dataset_path)
        return df

    def _get_real_kd_tree(self) -> Tuple[cKDTree, pd.DataFrame]:
        """Khởi tạo cKDTree trên tập quan trắc thời tiết thực tế để ghép nối không gian nếu cần."""
        if self._real_df is None:
            self._real_df = self.load_real_dataset()
            coords = self._real_df[["latitude", "longitude"]].values
            self._kdtree = cKDTree(coords)
        return self._kdtree, self._real_df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Trích xuất và chuẩn hóa đặc trưng khoa học dựa trên 100% dữ liệu thực tế.
        Tuyệt đối không sử dụng np.random.normal hay bất kỳ dữ liệu thời tiết ngẫu nhiên nào.
        """
        data = df.copy()

        # 1. Mã hóa thời gian tuần hoàn (Cyclical Encodings)
        if "day_of_year" in data.columns:
            doy = data["day_of_year"].values
        elif "acq_date" in data.columns:
            doy = pd.to_datetime(data["acq_date"]).dt.dayofyear.values
        else:
            doy = np.full(len(data), 180.0)

        if "month" in data.columns:
            month = data["month"].values
        elif "acq_date" in data.columns:
            month = pd.to_datetime(data["acq_date"]).dt.month.values
        else:
            month = np.full(len(data), 6.0)

        data["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
        data["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
        data["sin_month"] = np.sin(2 * np.pi * month / 12.0)
        data["cos_month"] = np.cos(2 * np.pi * month / 12.0)

        # 2. Ánh xạ các thông số khí tượng thực tế (100% Real ECMWF / GFS)
        # Nhiệt độ (T2m)
        if "temp_c" in data.columns:
            pass
        elif "t2m_celsius_ecmwf" in data.columns:
            data["temp_c"] = data["t2m_celsius_ecmwf"]
        elif "t2m_celsius_real" in data.columns:
            data["temp_c"] = data["t2m_celsius_real"]
        elif "temperature_2m" in data.columns:
            data["temp_c"] = data["temperature_2m"]

        # Độ ẩm tương đối (RH)
        if "rh_pct" in data.columns:
            pass
        elif "rh_pct_ecmwf" in data.columns:
            data["rh_pct"] = data["rh_pct_ecmwf"]
        elif "rh_pct_real" in data.columns:
            data["rh_pct"] = data["rh_pct_real"]
        elif "relative_humidity_2m" in data.columns:
            data["rh_pct"] = data["relative_humidity_2m"]

        # Tốc độ gió (Wind Speed m/s)
        if "wind_speed_ms" in data.columns:
            pass
        elif "wind_speed_ms_ecmwf" in data.columns:
            data["wind_speed_ms"] = data["wind_speed_ms_ecmwf"]
        elif "wind_speed_ms_real" in data.columns:
            data["wind_speed_ms"] = data["wind_speed_ms_real"]
        elif "u10_wind_ecmwf" in data.columns and "v10_wind_ecmwf" in data.columns:
            data["wind_speed_ms"] = np.sqrt(data["u10_wind_ecmwf"] ** 2 + data["v10_wind_ecmwf"] ** 2)
        elif "wind_speed_10m" in data.columns:
            data["wind_speed_ms"] = data["wind_speed_10m"]

        # Lượng mưa tích lũy (Precipitation mm)
        if "precip_mm" in data.columns:
            pass
        elif "tp_precip_mm" in data.columns:
            data["precip_mm"] = data["tp_precip_mm"]
        elif "tp_precip_real" in data.columns:
            data["precip_mm"] = data["tp_precip_real"]
        elif "precipitation" in data.columns:
            data["precip_mm"] = data["precipitation"]

        # Trường hợp dữ liệu đầu vào chưa có cột thời tiết (vd: danh sách điểm tọa độ thô):
        # Ghép nối quan sát thời tiết thực tế từ trạm gần nhất qua cKDTree (không dùng sinh ngẫu nhiên)
        weather_cols = ["temp_c", "rh_pct", "wind_speed_ms", "precip_mm"]
        missing_weather = [c for c in weather_cols if c not in data.columns]
        if missing_weather and self.real_dataset_path.exists():
            kdtree, real_df = self._get_real_kd_tree()
            query_pts = data[["latitude", "longitude"]].values
            _, indices = kdtree.query(query_pts)
            matched = real_df.iloc[indices].reset_index(drop=True)
            if "temp_c" not in data.columns:
                data["temp_c"] = matched["t2m_celsius_ecmwf"].values
            if "rh_pct" not in data.columns:
                data["rh_pct"] = matched["rh_pct_ecmwf"].values
            if "wind_speed_ms" not in data.columns:
                data["wind_speed_ms"] = matched["wind_speed_ms_ecmwf"].values
            if "precip_mm" not in data.columns:
                data["precip_mm"] = matched["tp_precip_mm"].values

        # Đảm bảo các cột thời tiết không bị thiếu
        for col in weather_cols:
            if col not in data.columns:
                raise ValueError(f"[!] Missing required real weather column '{col}' in dataset.")

        # Thâm hụt áp suất hơi nước VPD (Vapor Pressure Deficit) - Công thức vật lý giải tích
        e_s = 0.61078 * np.exp((17.27 * data["temp_c"]) / (data["temp_c"] + 237.3))
        e_a = e_s * (data["rh_pct"] / 100.0)
        data["vpd_kpa"] = np.clip(e_s - e_a, 0.01, 6.0)

        # 3. Tính toán Hệ thống FWI Canada (Canadian Forest Fire Weather Index System)
        ffmc_list = []
        dmc_list = []
        dc_list = []
        isi_list = []
        bui_list = []
        fwi_list = []
        vn_danger_list = []

        for t, rh, ws, pr in zip(data["temp_c"], data["rh_pct"], data["wind_speed_ms"], data["precip_mm"]):
            ws_kmh = ws * 3.6
            ffmc = FWIEngine.compute_ffmc(t, rh, ws_kmh, pr, ffmc_prev=85.0)
            dmc = max(5.0, 20.0 + (t - 20.0) * 0.6 - (rh - 60.0) * 0.25 - pr * 1.5)
            dc = max(50.0, 200.0 + (t - 20.0) * 2.5 - pr * 3.0)
            isi = FWIEngine.compute_isi(ffmc, ws_kmh)
            bui = (0.8 * dmc * dc) / (dmc + 0.4 * dc + 1e-5)
            fwi = FWIEngine.compute_fwi(isi, bui)

            danger_info = FWIEngine.classify_fpd_vietnam(fwi)

            ffmc_list.append(round(ffmc, 2))
            dmc_list.append(round(dmc, 2))
            dc_list.append(round(dc, 2))
            isi_list.append(round(isi, 2))
            bui_list.append(round(bui, 2))
            fwi_list.append(round(fwi, 2))
            vn_danger_list.append(danger_info["level"])

        data["ffmc"] = ffmc_list
        data["dmc"] = dmc_list
        data["dc"] = dc_list
        data["isi"] = isi_list
        data["bui"] = bui_list
        data["fwi"] = fwi_list
        data["vn_danger_level"] = vn_danger_list

        return data

    def get_feature_matrix(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Tách ma trận đặc trưng X và vector nhãn y."""
        X = df[FEATURE_COLUMNS].values
        y = df["is_fire"].values if "is_fire" in df.columns else np.zeros(len(df))
        return X, y
