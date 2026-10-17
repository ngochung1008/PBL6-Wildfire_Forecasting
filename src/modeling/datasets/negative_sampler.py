"""
src/modeling/datasets/negative_sampler.py
-----------------------------------------
[Modeling > Datasets: Sinh mẫu âm (Pseudo-Absence Generator)]
Thực hiện sinh các điểm không xảy ra cháy rừng (y = 0) để tạo thành bài toán
phân loại nhị phân không-thời gian (Spatio-Temporal Binary Classification).
Theo phương pháp luận quốc tế (Sayad et al. 2019, Tonini et al. 2020):
- Tỷ lệ lấy mẫu âm (Negative Ratio) linh hoạt (mặc định 1:1 hoặc 1:2).
- Vị trí mẫu âm được phân bố ngẫu nhiên trong phạm vi ranh giới Việt Nam (đất liền).
- Mốc thời gian được lấy ngẫu nhiên tương thích với phân phối thời gian của mẫu dương.
"""

from typing import Tuple, Optional
import numpy as np
import pandas as pd
from pathlib import Path

from src.core.config.settings import VIETNAM_BBOX, VIETNAM_PROVINCES


class WildfireNegativeSampler:
    """Sinh tập mẫu âm (Không cháy) kết hợp với mẫu dương (Có cháy từ FIRMS)."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        np.random.seed(random_state)

    def generate_balanced_dataset(
        self,
        positives_df: pd.DataFrame,
        negative_ratio: float = 1.0,
        max_samples: Optional[int] = 60000
    ) -> pd.DataFrame:
        """
        Sinh mẫu âm tương ứng với tập mẫu dương.
        
        Args:
            positives_df: DataFrame các điểm cháy viễn thám thực tế (y=1)
            negative_ratio: Tỷ lệ mẫu âm / mẫu dương (mặc định 1.0 = cân bằng 1:1)
            max_samples: Số lượng mẫu dương tối đa dùng để huấn luyện (để tối ưu RAM và tốc độ)
        """
        pos_df = positives_df.copy()
        if max_samples and len(pos_df) > max_samples:
            # Lấy mẫu phân tầng theo năm để đảm bảo tính liên tục 2018-2025
            pos_df = pos_df.groupby("year", group_keys=False).apply(
                lambda x: x.sample(n=min(len(x), int(max_samples / pos_df["year"].nunique())), random_state=self.random_state)
            )

        n_pos = len(pos_df)
        n_neg = int(n_pos * negative_ratio)

        # Gán nhãn cho tập dương
        pos_df["is_fire"] = 1
        pos_df["label"] = 1

        # Sinh tọa độ và thời gian cho tập âm
        # Lấy mẫu tọa độ theo phân bố các tỉnh thành có rừng của Việt Nam để đảm bảo tính thực tế
        provinces_list = list(VIETNAM_PROVINCES.keys())
        sampled_prov_keys = np.random.choice(provinces_list, size=n_neg, replace=True)

        neg_lats = []
        neg_lngs = []
        neg_prov_names = []

        for p_key in sampled_prov_keys:
            p_info = VIETNAM_PROVINCES[p_key]
            # Tạo độ lệch nhỏ ngẫu nhiên quanh tâm tỉnh (trong bán kính ~30km)
            lat_jitter = float(p_info["lat"] + np.random.uniform(-0.35, 0.35))
            lng_jitter = float(p_info["lng"] + np.random.uniform(-0.35, 0.35))

            # Giới hạn trong BBOX Việt Nam
            lat_jitter = np.clip(lat_jitter, VIETNAM_BBOX["min_lat"], VIETNAM_BBOX["max_lat"])
            lng_jitter = np.clip(lng_jitter, VIETNAM_BBOX["min_lon"], VIETNAM_BBOX["max_lon"])

            neg_lats.append(round(lat_jitter, 4))
            neg_lngs.append(round(lng_jitter, 4))
            neg_prov_names.append(p_info["name"])

        # Lấy ngẫu nhiên ngày tháng từ tập dương để đồng bộ phân bố mùa vụ
        sample_dates = pos_df["acq_date"].sample(n=n_neg, replace=True, random_state=self.random_state).values

        neg_df = pd.DataFrame({
            "latitude": neg_lats,
            "longitude": neg_lngs,
            "acq_date": sample_dates,
            "province": neg_prov_names,
            "frp": 0.0,
            "brightness_temp": 295.0,  # Nhiệt độ nền bình thường không phát xạ nhiệt
            "sensor": "SYNTHETIC_ABSENCE",
            "daynight": np.random.choice(["D", "N"], size=n_neg, p=[0.7, 0.3]),
            "is_fire": 0,
            "label": 0
        })

        # Phân rã thời gian cho tập âm
        neg_df["acq_date"] = pd.to_datetime(neg_df["acq_date"])
        neg_df["year"] = neg_df["acq_date"].dt.year
        neg_df["month"] = neg_df["acq_date"].dt.month
        neg_df["day"] = neg_df["acq_date"].dt.day
        neg_df["day_of_year"] = neg_df["acq_date"].dt.dayofyear

        # Đảm bảo các cột cốt lõi trùng khớp
        common_cols = [
            "latitude", "longitude", "acq_date", "year", "month", "day", "day_of_year",
            "province", "frp", "brightness_temp", "sensor", "daynight", "is_fire", "label"
        ]
        
        pos_df["acq_date"] = pd.to_datetime(pos_df["acq_date"])
        pos_clean = pos_df[[c for c in common_cols if c in pos_df.columns]].copy()
        neg_clean = neg_df[[c for c in common_cols if c in neg_df.columns]].copy()

        combined_df = pd.concat([pos_clean, neg_clean], ignore_index=True)
        combined_df = combined_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

        print(f"[OK] Generated balanced dataset: {len(combined_df):,} total samples "
              f"({n_pos:,} fires / {n_neg:,} non-fires, ratio={negative_ratio:.1f}).")

        return combined_df
