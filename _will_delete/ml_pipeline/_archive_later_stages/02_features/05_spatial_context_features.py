"""ml_pipeline/02_features/05_spatial_context_features.py
----------------------------------------------------------
Chuyên đề 5: Đặc trưng Ngữ cảnh Không gian Queen-8 (~15km) & Lịch sử Cháy Xuyên Biên Giới.

Ý nghĩa vật lý & nghiệp vụ:
- Xây dựng ma trận kề Queen-8 trên lưới `0.1°` (bao gồm cả ô vùng đệm biên giới 20km để bắt
  tín hiệu cháy lan từ Lào/Campuchia/Trung Quốc vào Việt Nam).
- Tính `fire_self_1d/3d/7d`, `fire_prev_30d`, `days_since_fire` và `neighbor_fire_1d/3d/7d`
  hoàn toàn nhân quả (`<= issue_date`).
- Tính `seasonal_fire_climatology` CHỈ trên tập Train (`2000–2022`) để đảm bảo 0% data leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_queen8_adjacency_matrix_01(grid_df: pd.DataFrame, step_deg: float = 0.1) -> np.ndarray:
    """Tạo ma trận kề Queen-8 `(N_cells, N_cells)` cho lưới `0.1°`."""
    n = len(grid_df)
    coord_to_idx = {
        (round(float(r.lat), 2), round(float(r.lon), 2)): i
        for i, r in enumerate(grid_df.itertuples(index=False))
    }
    adj = np.zeros((n, n), dtype=np.float32)
    for (la, lo), i in coord_to_idx.items():
        for dla in (-step_deg, 0.0, step_deg):
            for dlo in (-step_deg, 0.0, step_deg):
                if dla == 0.0 and dlo == 0.0:
                    continue
                j = coord_to_idx.get((round(la + dla, 2), round(lo + dlo, 2)))
                if j is not None:
                    adj[i, j] = 1.0
    return adj


def _causal_sum_2d(mat: np.ndarray, window: int) -> np.ndarray:
    csum = np.cumsum(np.pad(mat.astype(np.float64), ((1, 0), (0, 0)), mode="constant"), axis=0)
    idx = np.arange(mat.shape[0])
    start = np.maximum(0, idx - window + 1)
    return (csum[idx + 1] - csum[start]).astype(np.float32)


def compute_spatial_fire_context_2d(
    fire_count_panel: np.ndarray,
    adj_q8: np.ndarray,
    dates: pd.DatetimeIndex,
    train_end_year: int = 2022,
) -> dict[str, np.ndarray]:
    """Tính toàn bộ đặc trưng cháy bản thân, cháy lân cận Queen-8 và khí hậu cháy theo mùa."""
    t_len, n_cells = fire_count_panel.shape
    f_self_1d = fire_count_panel.astype(np.float32)
    f_self_3d = _causal_sum_2d(fire_count_panel, 3)
    f_self_7d = _causal_sum_2d(fire_count_panel, 7)
    f_prev_30d = _causal_sum_2d(fire_count_panel, 30)

    # Số ngày kể từ lần cháy gần nhất (cap 365 ngày)
    dsf = np.full((t_len, n_cells), 365, dtype=np.int16)
    cur_dsf = np.full(n_cells, 365, dtype=np.int16)
    for ti in range(t_len):
        has_fire = fire_count_panel[ti] > 0
        cur_dsf = np.where(has_fire, 0, np.minimum(cur_dsf + 1, 365)).astype(np.int16)
        dsf[ti] = cur_dsf

    # Lân cận Queen-8 (bao gồm cả ô vùng đệm 20km ngoài biên giới)
    nbr_daily = (fire_count_panel @ adj_q8.T).astype(np.float32)
    nbr_1d = nbr_daily
    nbr_3d = _causal_sum_2d(nbr_daily, 3)
    nbr_7d = _causal_sum_2d(nbr_daily, 7)

    # Mật độ cháy lịch sử theo mùa (chỉ tính trên Train <= 2022 để chống data leakage)
    train_mask = dates.year <= train_end_year
    months = dates.month.to_numpy(dtype=np.int32)
    clim_mat = np.zeros((t_len, n_cells), dtype=np.float32)
    for m in range(1, 13):
        tr_m = train_mask & (months == m)
        mean_m = (fire_count_panel[tr_m] > 0).mean(axis=0).astype(np.float32) if tr_m.any() else np.zeros(n_cells, dtype=np.float32)
        clim_mat[months == m] = mean_m[None, :]

    return {
        "fire_self_1d": f_self_1d,
        "fire_self_3d": f_self_3d,
        "fire_self_7d": f_self_7d,
        "fire_prev_30d": f_prev_30d,
        "days_since_fire": dsf,
        "neighbor_fire_1d": nbr_1d,
        "neighbor_fire_3d": nbr_3d,
        "neighbor_fire_7d": nbr_7d,
        "seasonal_fire_climatology": clim_mat,
    }
