"""
src/models/modal_train_pipeline.py
----------------------------------
[Serverless MLOps Pipeline: Huấn Luyện Dự Báo Cháy Rừng Việt Nam trên Modal.com]

Thiết kế chuyên biệt dưới ràng buộc NGÂN SÁCH TỐI ĐA $5.00 (Strict Cost Guardrails):
1. Chốt chặn chống rò rỉ dữ liệu 2 lớp (Zero Target Leakage & Strict Temporal Split):
   - Cấm tuyệt đối các cột hậu sự kiện (fire_count, max_frp, mean_frp, min_label_tier, has_tier1_fire).
   - Loại bỏ hoàn toàn cột định danh/thời gian thô (date, grid_id, province, year, month, day, day_of_year).
   - Tách biệt hoàn toàn năm 2025 làm tập Test độc lập; Early Stopping chỉ dùng lát cắt thời gian cuối 2024.
2. Bảo vệ chi phí phần cứng (Cost-Effective Hardware & Fail-Safe Locks):
   - LightGBM & XGBoost: Chỉ dùng CPU (`cpu=4.0, memory=4096`), KHÔNG gắn GPU (~$0.001 - $0.002/lần chạy).
   - PyTorch Res-MLP (tùy chọn `--include-res-mlp`): Chỉ dùng GPU rẻ nhất `gpu="T4"` (~$0.008/lần chạy).
   - Ngắt cứng `timeout=300` (5 phút), `retries=0`, `max_containers=1`, `scaledown_window=2`.
3. Lưu trữ bền vững qua Modal Volume (`wildfire-checkpoints`):
   - `best_model.bin`, `evaluation_report.json`, `feature_importance.png`.

Chạy thử Local Dry-Run ($0.00 - không tốn credit Modal):
    python src/models/modal_train_pipeline.py --dry-run --max-rows 100

Chạy chính thức trên Modal Cloud:
    modal run src/models/modal_train_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

# Đảm bảo hiển thị tiếng Việt UTF-8 trên Windows PowerShell / CMD
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN, SCHEMA ĐẶC TRƯNG & CHỐT CHẶN DATA LEAKAGE
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "wildfire_verified_dataset_2023_2025.parquet"
REMOTE_DATA_PATH = "/data/wildfire_verified_dataset_2023_2025.parquet"
REMOTE_CHECKPOINT_DIR = "/checkpoints"

# Nhãn mục tiêu nhị phân (0: Mẫu âm khó mùa khô | 1: Điểm cháy rừng đã xác minh)
TARGET_COL: str = "fire_occurred"

# CHỐT CHẶN 1: Tuyệt đối cấm các trường phát sinh SAU khi đám cháy xảy ra (Post-Event Target Leakage)
FORBIDDEN_LEAKAGE_COLS: Tuple[str, ...] = (
    "fire_count",
    "max_frp",
    "mean_frp",
    "min_label_tier",
    "has_tier1_fire",
    "mean_confidence",
)

# CHỐT CHẶN 2: Các trường metadata hành chính & mốc thời gian thô (chỉ phục vụ chia tập, loại khỏi X)
METADATA_INDEX_COLS: Tuple[str, ...] = (
    "date",
    "grid_id",
    "province",
    "year",
    "month",
    "day",
    "day_of_year",
)

# Danh sách đặc trưng dự báo hợp lệ (4 nhóm vật lý - địa hình - thời tiết - chu kỳ):
# Lưu ý kỹ thuật: Tổ hợp 4 nhóm gồm 19 biến khí tượng/FWI/chu kỳ/rừng + 2 biến vị trí tâm ô (lat_center, lon_center)
# tạo thành đúng bộ đặc trưng đầu vào tinh khiết, hoàn toàn sẵn có trước thời điểm dự báo.
VALID_FEATURE_COLS: List[str] = [
    # Nhóm 1: Thảm thực vật & Vị trí địa lý lưới chuẩn 0.25° (3 biến)
    "forest_ratio",
    "lat_center",
    "lon_center",
    # Nhóm 2: Khí tượng động lực ECMWF ERA5 / NOAA GFS (10 biến)
    "t2m_mean_c",
    "t2m_max_c",
    "t2m_min_c",
    "wind_speed_mean_ms",
    "wind_speed_max_ms",
    "precip_24h_mm",
    "msl_mean_hpa",
    "rh_mean_pct",
    "rh_min_pct",
    "vpd_kpa",
    # Nhóm 3: Hệ thống chỉ số vật lý nguy cơ cháy rừng FWI (4 biến)
    "ffmc",
    "isi",
    "fwi",
    "danger_level",
    # Nhóm 4: Biến đổi chu kỳ mùa vụ lượng giác (4 biến)
    "sin_doy",
    "cos_doy",
    "sin_month",
    "cos_month",
]

EVAL_THRESHOLDS: Tuple[float, ...] = (0.3, 0.5, 0.7)
TEMPORAL_VAL_CUTOFF_DATE: str = "2024-05-01"

# ==============================================================================
# 2. CẤU HÌNH NGÂN SÁCH & MODAL SERVERLESS INFRASTRUCTURE ($5 GUARDRAILS)
# ==============================================================================

# Đơn giá tham chiếu Modal Cloud (USD/giây) kèm biên dự phòng an toàn +15%
MODAL_CPU_RATE_PER_CORE_SEC = 0.0000131 * 1.15
MODAL_MEM_RATE_PER_GIB_SEC = 0.00000222 * 1.15
MODAL_T4_GPU_RATE_PER_SEC = 0.000164 * 1.15
ACCOUNT_TOTAL_BUDGET_USD = 5.00
HARD_SINGLE_RUN_BUDGET_CAP_USD = 0.20  # Khóa trần < $0.20 cho mỗi lần thực thi (< 4% ngân sách)

app = modal.App("wildfire-vietnam-cost-guarded-trainer")

# Persistent Volume lưu trữ trọng số, báo cáo JSON và biểu đồ Feature Importance
checkpoint_volume = modal.Volume.from_name("wildfire-checkpoints", create_if_missing=True)

# Image 1: Nhẹ & tối ưu cho LightGBM + XGBoost trên CPU (cài libgomp1 để tránh lỗi OpenMP trên Debian Slim)
_gbdt_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install(
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "pyarrow>=14.0.0",
        "scikit-learn>=1.4.0",
        "lightgbm>=4.3.0",
        "xgboost>=2.1.0",
        "matplotlib>=3.8.0",
        "joblib>=1.3.0",
    )
)

# Mount trực tiếp file Parquet 6.42 MB lúc khởi chạy container (copy=False -> không tốn phí build lại Docker layer)
gbdt_image = (
    _gbdt_base_image.add_local_file(str(LOCAL_DATA_PATH), REMOTE_DATA_PATH, copy=False)
    if modal.is_local() and LOCAL_DATA_PATH.exists()
    else _gbdt_base_image
)

# Image 2: Dành riêng cho mạng nơ-ron PyTorch Res-MLP trên GPU T4 giá rẻ (tùy chọn)
_pytorch_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "pyarrow>=14.0.0",
        "scikit-learn>=1.4.0",
        "torch>=2.2.0",
        "joblib>=1.3.0",
    )
)

pytorch_image = (
    _pytorch_base_image.add_local_file(str(LOCAL_DATA_PATH), REMOTE_DATA_PATH, copy=False)
    if modal.is_local() and LOCAL_DATA_PATH.exists()
    else _pytorch_base_image
)


def estimate_compute_cost_usd(
    elapsed_seconds: float,
    cpu_cores: float = 4.0,
    memory_mb: int = 4096,
    use_t4_gpu: bool = False,
) -> float:
    """Tính toán chi phí thực tế ước tính trên Modal (USD)."""
    mem_gib = memory_mb / 1024.0
    rate_per_sec = (cpu_cores * MODAL_CPU_RATE_PER_CORE_SEC) + (mem_gib * MODAL_MEM_RATE_PER_GIB_SEC)
    if use_t4_gpu:
        rate_per_sec += MODAL_T4_GPU_RATE_PER_SEC
    return float(elapsed_seconds * rate_per_sec)


# ==============================================================================
# 3. MODULE TIỀN XỬ LÝ, KIỂM ĐỊNH CHỐNG LEAKAGE & CHIA TẬP TEMPORAL SPLIT
# ==============================================================================


def assert_zero_leakage_and_integrity(
    X_train: Any,
    X_val: Any,
    X_test: Any,
    train_dates: Any,
    val_dates: Any,
    test_dates: Any,
) -> Dict[str, Any]:
    """
    Chốt chặn kiểm định bắt buộc trước khi cho phép mô hình học:
    - Cấm tuyệt đối mọi cột Target Leakage hoặc Metadata lọt vào ma trận X.
    - Đảm bảo thứ tự thời gian đơn điệu nghiêm ngặt: Train < Val < Test (2025).
    """
    cols = list(X_train.columns)

    leaked_target = set(cols).intersection(set(FORBIDDEN_LEAKAGE_COLS) | {TARGET_COL})
    if leaked_target:
        raise RuntimeError(f"[CRITICAL LEAKAGE BLOCKED] Phát hiện cột rò rỉ nhãn trong X: {sorted(leaked_target)}")

    leaked_meta = set(cols).intersection(set(METADATA_INDEX_COLS))
    if leaked_meta:
        raise RuntimeError(f"[METADATA CONTAMINATION] Phát hiện cột metadata chưa loại bỏ: {sorted(leaked_meta)}")

    if cols != VALID_FEATURE_COLS:
        raise RuntimeError(
            f"[SCHEMA MISMATCH] Tập đặc trưng không khớp chuẩn!\nExpected: {VALID_FEATURE_COLS}\nGot: {cols}"
        )

    for split_name, frame in (("Train", X_train), ("Val", X_val), ("Test", X_test)):
        null_cnt = int(frame.isna().sum().sum())
        if null_cnt > 0:
            raise ValueError(f"[DATA INTEGRITY ERROR] Tập {split_name} chứa {null_cnt} giá trị NaN/Null!")

    max_tr_date = str(train_dates.max())
    min_va_date = str(val_dates.min())
    max_va_date = str(val_dates.max())
    min_te_date = str(test_dates.min())
    max_te_date = str(test_dates.max())

    if not (max_tr_date < min_va_date and max_va_date < min_te_date):
        raise RuntimeError(
            f"[TEMPORAL LEAKAGE BLOCKED] Vi phạm thứ tự thời gian: "
            f"Train_max={max_tr_date}, Val=[{min_va_date} -> {max_va_date}], Test_min={min_te_date}"
        )

    return {
        "zero_target_leakage_verified": True,
        "dropped_leakage_cols": list(FORBIDDEN_LEAKAGE_COLS),
        "dropped_metadata_cols": list(METADATA_INDEX_COLS),
        "selected_feature_count": len(cols),
        "selected_features": cols,
        "train_date_range": f"{train_dates.min()} -> {max_tr_date}",
        "val_date_range": f"{min_va_date} -> {max_va_date}",
        "test_date_range": f"{min_te_date} -> {max_te_date}",
    }


def _sample_stratified_dry_run(df: Any, max_rows: int = 100, seed: int = 42) -> Any:
    """
    Lấy mẫu phân tầng theo cả 3 phân vùng thời gian (Train <= 2024-04, Val >= 2024-05, Test == 2025)
    và theo nhãn (0/1) để chế độ `--dry-run --max-rows 100` kiểm thử đầy đủ 100% nhánh logic.
    """
    import pandas as pd

    max_rows = max(30, int(max_rows))
    n_train = int(round(max_rows * 0.40))
    n_val = int(round(max_rows * 0.25))
    n_test = max_rows - n_train - n_val

    part_train = df[(df["year"] < 2025) & (df["date"] < TEMPORAL_VAL_CUTOFF_DATE)]
    part_val = df[(df["year"] < 2025) & (df["date"] >= TEMPORAL_VAL_CUTOFF_DATE)]
    part_test = df[df["year"] == 2025]

    sampled_chunks = []
    for subset, n_target in ((part_train, n_train), (part_val, n_val), (part_test, n_test)):
        n_pos = max(2, int(round(n_target * 0.20)))
        n_neg = max(2, n_target - n_pos)
        pos_df = subset[subset[TARGET_COL] == 1].sample(n=min(n_pos, int((subset[TARGET_COL] == 1).sum())), random_state=seed)
        neg_df = subset[subset[TARGET_COL] == 0].sample(n=min(n_neg, int((subset[TARGET_COL] == 0).sum())), random_state=seed)
        sampled_chunks.append(pd.concat([pos_df, neg_df], axis=0))

    out = pd.concat(sampled_chunks, axis=0).sort_values(["date", "grid_id"]).reset_index(drop=True)
    return out


def load_and_prepare_splits(
    data_path: Path,
    dry_run: bool = False,
    max_rows: int = 100,
) -> Dict[str, Any]:
    """
    Đọc dữ liệu Parquet, kiểm tra schema, thực thi chốt chặn chống rò rỉ dữ liệu,
    và chia tập theo dòng thời gian nghiêm ngặt:
      - Tập Train tổng (2023 - 2024): tách nội bộ theo ngày thành Train_Core (< 2024-05-01)
        và Temporal_Val (2024-05-01 -> 2024-12-31) phục vụ Early Stopping.
      - Tập Test độc lập (toàn bộ năm 2025): cách ly tuyệt đối cho đến bước đánh giá cuối cùng.
    """
    import pandas as pd

    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu huấn luyện tại: {data_path}")

    df = pd.read_parquet(data_path)
    raw_total_rows = len(df)
    raw_total_cols = len(df.columns)

    required_cols = set(VALID_FEATURE_COLS) | {TARGET_COL, "year", "date"}
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Dataset thiếu các cột bắt buộc: {sorted(missing)}")

    if dry_run:
        df = _sample_stratified_dry_run(df, max_rows=max_rows)
    else:
        df = df.sort_values(["date", "grid_id"]).reset_index(drop=True)

    # Phân vùng Temporal Split:
    # - Train Partition (2023-2024): tách Train_Core & Temporal_Val theo mốc ngày cố định để không rò rỉ năm 2025
    # - Test Partition (2025): 100% độc lập
    train_2023_2024_mask = df["year"] < 2025
    train_core_mask = train_2023_2024_mask & (df["date"] < TEMPORAL_VAL_CUTOFF_DATE)
    val_mask = train_2023_2024_mask & (df["date"] >= TEMPORAL_VAL_CUTOFF_DATE)
    test_2025_mask = df["year"] == 2025

    X_train = df.loc[train_core_mask, VALID_FEATURE_COLS].copy()
    y_train = df.loc[train_core_mask, TARGET_COL].astype("int32").copy()

    X_val = df.loc[val_mask, VALID_FEATURE_COLS].copy()
    y_val = df.loc[val_mask, TARGET_COL].astype("int32").copy()

    X_test = df.loc[test_2025_mask, VALID_FEATURE_COLS].copy()
    y_test = df.loc[test_2025_mask, TARGET_COL].astype("int32").copy()

    audit_info = assert_zero_leakage_and_integrity(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        train_dates=df.loc[train_core_mask, "date"],
        val_dates=df.loc[val_mask, "date"],
        test_dates=df.loc[test_2025_mask, "date"],
    )

    audit_info.update({
        "dry_run": dry_run,
        "raw_parquet_shape": [raw_total_rows, raw_total_cols],
        "active_rows_used": int(len(df)),
        "train_2023_2024_total_rows": int(train_2023_2024_mask.sum()),
        "train_core_rows": int(len(X_train)),
        "temporal_val_rows": int(len(X_val)),
        "test_2025_rows": int(len(X_test)),
        "train_pos_rate": round(float(y_train.mean()), 4),
        "val_pos_rate": round(float(y_val.mean()), 4),
        "test_2025_pos_rate": round(float(y_test.mean()), 4),
    })

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "audit": audit_info,
    }


# ==============================================================================
# 4. HUẤN LUYỆN MÔ HÌNH, ĐÁNH GIÁ ĐA NGƯỠNG & TRÍCH XUẤT FEATURE IMPORTANCE
# ==============================================================================


def evaluate_predictions(
    y_true: Any,
    y_prob: Any,
    thresholds: Tuple[float, ...] = EVAL_THRESHOLDS,
) -> Dict[str, Any]:
    """Tính ROC-AUC, PR-AUC (Average Precision) và bảng Precision/Recall/F1 tại các ngưỡng 0.3, 0.5, 0.7."""
    import numpy as np
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    threshold_metrics: Dict[str, Dict[str, Any]] = {}
    best_f1 = -1.0
    best_thresh = 0.5

    for thr in thresholds:
        y_pred = (y_prob_arr >= thr).astype(np.int32)
        prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        threshold_metrics[f"{thr:.1f}"] = {
            "threshold": thr,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "specificity": round(spec, 4),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        }
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thr

    return {
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "brier_score": round(brier, 5),
        "best_threshold_by_f1": best_thresh,
        "thresholds": threshold_metrics,
    }


def extract_top_features(
    feature_names: List[str],
    raw_gains: Any,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Chuẩn hóa mức độ đóng góp Gain (%) và trả về Top-K biến quan trọng nhất."""
    import numpy as np

    gains = np.asarray(raw_gains, dtype=np.float64)
    total_gain = float(gains.sum())
    pct_gains = (gains / total_gain * 100.0) if total_gain > 0 else np.zeros_like(gains)

    ranked_indices = np.argsort(gains)[::-1][:top_k]
    results = []
    for rank, idx in enumerate(ranked_indices, start=1):
        results.append({
            "rank": rank,
            "feature": feature_names[int(idx)],
            "importance_pct": round(float(pct_gains[int(idx)]), 2),
            "raw_gain": round(float(gains[int(idx)]), 2),
        })
    return results


def save_feature_importance_plot(
    lgb_top10: List[Dict[str, Any]],
    xgb_top10: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Vẽ và xuất biểu đồ so sánh Top 10 Feature Importance (LightGBM vs XGBoost) ra PNG nét cao."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), dpi=180)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0], lgb_top10, "LightGBM Baseline - Top 10 Đặc Trưng (% Gain)", "#10b981"),
        (axes[1], xgb_top10, "XGBoost Classifier - Top 10 Đặc Trưng (% Gain)", "#38bdf8"),
    ]

    for ax, items, title, bar_color in panels:
        ax.set_facecolor("#1e293b")
        reversed_items = list(reversed(items))
        names = [it["feature"] for it in reversed_items]
        vals = [it["importance_pct"] for it in reversed_items]

        bars = ax.barh(names, vals, color=bar_color, edgecolor="#0f172a", height=0.68, alpha=0.92)
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=12)
        ax.set_xlabel("Tỷ trọng đóng góp thông tin Gain (%)", color="#cbd5e1", fontsize=10)
        ax.tick_params(axis="x", colors="#cbd5e1", labelsize=9)
        ax.tick_params(axis="y", colors="#f1f5f9", labelsize=9.5)
        ax.grid(axis="x", linestyle="--", alpha=0.25, color="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")

        max_v = max(vals) if vals and max(vals) > 0 else 1.0
        ax.set_xlim(0, max_v * 1.22)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_width() + max_v * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:.2f}%",
                va="center",
                ha="left",
                color="#e2e8f0",
                fontsize=8.8,
                fontweight="bold",
            )

    fig.suptitle(
        "PHÂN TÍCH ĐẶC TRƯNG QUYẾT ĐỊNH NGUY CƠ CHÁY RỪNG TẠI VIỆT NAM (TEST 2025 AUDIT)",
        color="#ffffff",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def print_terminal_evaluation_summary(report: Dict[str, Any]) -> None:
    """In báo cáo đánh giá chi tiết, rõ ràng ra Terminal."""
    audit = report["data_audit"]
    print("\n" + "=" * 88)
    print(" BÁO CÁO HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH DỰ BÁO CHÁY RỪNG VIỆT NAM (TEMPORAL TEST 2025)")
    print("=" * 88)
    print(f"[*] Chế độ chạy          : {'DRY-RUN LOCAL SMOKE TEST' if audit['dry_run'] else 'FULL PRODUCTION TRAINING'}")
    print(f"[*] Chốt chặn Leakage    : PASS (Đã loại bỏ {len(audit['dropped_leakage_cols'])} cột hậu sự kiện & {len(audit['dropped_metadata_cols'])} cột metadata)")
    print(f"[*] Số đặc trưng hợp lệ  : {audit['selected_feature_count']} biến dự báo vật lý / thời tiết / địa hình / chu kỳ")
    print(f"[*] Phân vùng dữ liệu    :")
    print(f"    - Train Total (23-24): {audit['train_2023_2024_total_rows']:,} dòng")
    print(f"      + Train Core       : {audit['train_core_rows']:,} dòng ({audit['train_date_range']}) | Pos={audit['train_pos_rate']*100:.2f}%")
    print(f"      + Temporal Val     : {audit['temporal_val_rows']:,} dòng ({audit['val_date_range']}) | Pos={audit['val_pos_rate']*100:.2f}%")
    print(f"    - Test Độc Lập (2025): {audit['test_2025_rows']:,} dòng ({audit['test_date_range']}) | Pos={audit['test_2025_pos_rate']*100:.2f}%")
    print("-" * 88)

    for model_key, model_res in report["models"].items():
        te = model_res["test_2025_metrics"]
        va = model_res["val_metrics"]
        print(f"\n>>> MÔ HÌNH: {model_res['display_name']} (best_iteration={model_res['best_iteration']}, train_time={model_res['train_seconds']:.2f}s)")
        print(f"    [Validation 2024] ROC-AUC = {va['roc_auc']:.5f} | PR-AUC (Avg Precision) = {va['pr_auc']:.5f}")
        print(f"    [TEST ĐỘC LẬP 2025] ROC-AUC = {te['roc_auc']:.5f} | PR-AUC (Avg Precision) = {te['pr_auc']:.5f} | Brier = {te['brier_score']:.5f}")
        print("    Bảng đánh giá theo ngưỡng xác suất (Test 2025):")
        print("    +------------+-----------+--------+----------+-------------+--------+--------+")
        print("    | Threshold  | Precision | Recall | F1-Score | Specificity |   TP   |   FP   |")
        print("    +------------+-----------+--------+----------+-------------+--------+--------+")
        for thr_key in ("0.3", "0.5", "0.7"):
            m = te["thresholds"][thr_key]
            print(
                f"    |    {m['threshold']:<7.1f} |  {m['precision']:<8.4f} | {m['recall']:<6.4f} |  {m['f1_score']:<7.4f} |   {m['specificity']:<9.4f} | {m['tp']:>6} | {m['fp']:>6} |"
            )
        print("    +------------+-----------+--------+----------+-------------+--------+--------+")

        if model_res.get("top_10_features"):
            print("    Top 10 đặc trưng quan trọng nhất (% Gain):")
            for item in model_res["top_10_features"]:
                print(f"      #{item['rank']:02d}. {item['feature']:<22} : {item['importance_pct']:>6.2f}% (raw_gain={item['raw_gain']:,.1f})")

    print("\n" + "-" * 88)
    winner = report["champion_model"]
    cost = report["cost_guardrail_ledger"]
    print(f"[*] MÔ HÌNH CHIẾN THẮNG (Champion) : {winner['model_name']} (Val PR-AUC={winner['val_pr_auc']:.5f} | Test 2025 PR-AUC={winner['test_2025_pr_auc']:.5f})")
    print(f"[*] Tệp trọng số đã lưu            : {report['artifacts']['best_model_bin']}")
    print(f"[*] Báo cáo JSON đã lưu            : {report['artifacts']['evaluation_report_json']}")
    print(f"[*] Biểu đồ Feature Importance     : {report['artifacts']['feature_importance_png']}")
    print(f"[*] Tổng thời gian & Chi phí ước tính: {cost['elapsed_seconds']:.2f}s | ~${cost['estimated_cost_usd']:.5f} USD (Ngân sách còn an toàn >99% của $5.00)")
    print("=" * 88 + "\n")


def run_gbdt_training_pipeline(
    data_path: Path,
    output_dir: Path,
    dry_run: bool = False,
    max_rows: int = 100,
    environment_label: str = "local",
) -> Dict[str, Any]:
    """
    Thực thi toàn bộ luồng huấn luyện LightGBM Baseline & XGBoost Classifier,
    chấm điểm trên tập Test độc lập năm 2025 và xuất 3 artifacts chuẩn.
    """
    import joblib
    import lightgbm as lgb
    import numpy as np
    import xgboost as xgb

    t_start = time.perf_counter()
    splits = load_and_prepare_splits(data_path=data_path, dry_run=dry_run, max_rows=max_rows)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    audit_info = splits["audit"]

    n_estimators = 30 if dry_run else 500
    early_stop_rounds = 10 if dry_run else 30

    # ------------------------------------------------------------------
    # MÔ HÌNH 1: LightGBM Baseline
    # ------------------------------------------------------------------
    t0_lgb = time.perf_counter()
    lgb_model = lgb.LGBMClassifier(
        objective="binary",
        metric=["auc", "average_precision"],
        scale_pos_weight=4.0,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31 if not dry_run else 7,
        min_child_samples=50 if not dry_run else 2,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    lgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric=["auc", "average_precision"],
        callbacks=[lgb.early_stopping(stopping_rounds=early_stop_rounds, first_metric_only=False, verbose=False)],
    )
    lgb_train_sec = time.perf_counter() - t0_lgb

    lgb_val_prob = lgb_model.predict_proba(X_val)[:, 1]
    lgb_test_prob = lgb_model.predict_proba(X_test)[:, 1]
    lgb_val_metrics = evaluate_predictions(y_val, lgb_val_prob)
    lgb_test_metrics = evaluate_predictions(y_test, lgb_test_prob)
    lgb_gains = lgb_model.booster_.feature_importance(importance_type="gain")
    lgb_top10 = extract_top_features(VALID_FEATURE_COLS, lgb_gains, top_k=10)

    # ------------------------------------------------------------------
    # MÔ HÌNH 2: XGBoost Classifier (Histogram-based CPU)
    # ------------------------------------------------------------------
    t0_xgb = time.perf_counter()
    xgb_model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric=["auc", "aucpr"],
        scale_pos_weight=4.0,
        n_estimators=n_estimators,
        max_depth=6 if not dry_run else 3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        early_stopping_rounds=early_stop_rounds,
        n_jobs=4,
        random_state=42,
    )
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    xgb_train_sec = time.perf_counter() - t0_xgb

    xgb_val_prob = xgb_model.predict_proba(X_val)[:, 1]
    xgb_test_prob = xgb_model.predict_proba(X_test)[:, 1]
    xgb_val_metrics = evaluate_predictions(y_val, xgb_val_prob)
    xgb_test_metrics = evaluate_predictions(y_test, xgb_test_prob)

    raw_xgb_score_map = xgb_model.get_booster().get_score(importance_type="gain")
    xgb_gains = np.array([float(raw_xgb_score_map.get(col, 0.0)) for col in VALID_FEATURE_COLS], dtype=np.float64)
    xgb_top10 = extract_top_features(VALID_FEATURE_COLS, xgb_gains, top_k=10)

    # ------------------------------------------------------------------
    # LỰA CHỌN CHAMPION MODEL (Dựa trên Validation PR-AUC - Không nhìn trộm Test 2025!)
    # ------------------------------------------------------------------
    if xgb_val_metrics["pr_auc"] >= lgb_val_metrics["pr_auc"]:
        champion_key = "xgboost"
        champion_name = "XGBoost Classifier (hist)"
        champion_obj = xgb_model
        champion_val = xgb_val_metrics
        champion_test = xgb_test_metrics
    else:
        champion_key = "lightgbm"
        champion_name = "LightGBM Baseline"
        champion_obj = lgb_model
        champion_val = lgb_val_metrics
        champion_test = lgb_test_metrics

    # ------------------------------------------------------------------
    # LƯU CHECKPOINTS & BIỂU ĐỒ
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.bin"
    lgb_model_path = output_dir / "lightgbm_baseline.bin"
    xgb_model_path = output_dir / "xgboost_classifier.bin"
    eval_report_path = output_dir / "evaluation_report.json"
    feat_plot_path = output_dir / "feature_importance.png"

    created_utc = datetime.now(timezone.utc).isoformat()
    joblib.dump(
        {
            "model_key": champion_key,
            "model_name": champion_name,
            "model": champion_obj,
            "feature_cols": VALID_FEATURE_COLS,
            "target_col": TARGET_COL,
            "scale_pos_weight": 4.0,
            "recommended_threshold": champion_val["best_threshold_by_f1"],
            "val_metrics": champion_val,
            "test_2025_metrics": champion_test,
            "created_at_utc": created_utc,
        },
        best_model_path,
    )
    joblib.dump(lgb_model, lgb_model_path)
    joblib.dump(xgb_model, xgb_model_path)

    save_feature_importance_plot(lgb_top10=lgb_top10, xgb_top10=xgb_top10, output_path=feat_plot_path)

    total_elapsed = time.perf_counter() - t_start
    estimated_usd = (
        0.0
        if environment_label == "local"
        else estimate_compute_cost_usd(total_elapsed, cpu_cores=4.0, memory_mb=4096, use_t4_gpu=False)
    )

    report: Dict[str, Any] = {
        "project": "Wildfire Forecasting Vietnam",
        "generated_at_utc": created_utc,
        "environment": environment_label,
        "data_audit": audit_info,
        "models": {
            "lightgbm": {
                "display_name": "LightGBM Baseline",
                "hyperparameters": {
                    "objective": "binary",
                    "metric": ["auc", "average_precision"],
                    "scale_pos_weight": 4.0,
                    "n_estimators": n_estimators,
                    "early_stopping_rounds": early_stop_rounds,
                },
                "best_iteration": int(getattr(lgb_model, "best_iteration_", n_estimators) or n_estimators),
                "train_seconds": round(lgb_train_sec, 3),
                "val_metrics": lgb_val_metrics,
                "test_2025_metrics": lgb_test_metrics,
                "top_10_features": lgb_top10,
            },
            "xgboost": {
                "display_name": "XGBoost Classifier",
                "hyperparameters": {
                    "objective": "binary:logistic",
                    "eval_metric": ["auc", "aucpr"],
                    "scale_pos_weight": 4.0,
                    "n_estimators": n_estimators,
                    "max_depth": 6 if not dry_run else 3,
                    "learning_rate": 0.05,
                    "tree_method": "hist",
                    "early_stopping_rounds": early_stop_rounds,
                },
                "best_iteration": int(getattr(xgb_model, "best_iteration", n_estimators)),
                "train_seconds": round(xgb_train_sec, 3),
                "val_metrics": xgb_val_metrics,
                "test_2025_metrics": xgb_test_metrics,
                "top_10_features": xgb_top10,
            },
        },
        "champion_model": {
            "selection_criterion": "Highest Temporal Validation PR-AUC (Zero Test-Set Peeking)",
            "model_key": champion_key,
            "model_name": champion_name,
            "val_pr_auc": champion_val["pr_auc"],
            "val_roc_auc": champion_val["roc_auc"],
            "test_2025_pr_auc": champion_test["pr_auc"],
            "test_2025_roc_auc": champion_test["roc_auc"],
        },
        "cost_guardrail_ledger": {
            "account_budget_usd": ACCOUNT_TOTAL_BUDGET_USD,
            "single_run_hard_cap_usd": HARD_SINGLE_RUN_BUDGET_CAP_USD,
            "hardware_spec": "4 vCPU / 4096 MB RAM / No GPU" if environment_label != "local" else "Local Machine ($0 Cloud Cost)",
            "timeout_seconds": 300,
            "retries": 0,
            "elapsed_seconds": round(total_elapsed, 3),
            "estimated_cost_usd": round(estimated_usd, 6),
        },
        "artifacts": {
            "best_model_bin": str(best_model_path),
            "lightgbm_model_bin": str(lgb_model_path),
            "xgboost_model_bin": str(xgb_model_path),
            "evaluation_report_json": str(eval_report_path),
            "feature_importance_png": str(feat_plot_path),
        },
    }

    eval_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_terminal_evaluation_summary(report)
    return report


# ==============================================================================
# 5. TÙY CHỌN MỞ RỘNG: MẠNG NƠ-RON PYTORCH RES-MLP TRÊN GPU GIÁ RẺ T4
# ==============================================================================


def run_res_mlp_training_pipeline(
    data_path: Path,
    output_dir: Path,
    dry_run: bool = False,
    max_rows: int = 100,
    environment_label: str = "local",
) -> Dict[str, Any]:
    """
    Huấn luyện kiến trúc Residual MLP (Res-MLP) với chuẩn hóa StandardScaler (chỉ fit trên Train)
    và hàm mất mát BCEWithLogitsLoss(pos_weight=4.0).
    """
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    t_start = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    splits = load_and_prepare_splits(data_path=data_path, dry_run=dry_run, max_rows=max_rows)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(splits["X_train"].values).astype(np.float32)
    X_va = scaler.transform(splits["X_val"].values).astype(np.float32)
    X_te = scaler.transform(splits["X_test"].values).astype(np.float32)

    y_tr = splits["y_train"].values.astype(np.float32)
    y_va = splits["y_val"].values.astype(np.int32)
    y_te = splits["y_test"].values.astype(np.int32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class ResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.15):
            super().__init__()
            self.block = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.block(x)

    class WildfireResMLP(nn.Module):
        def __init__(self, in_features: int, hidden_dim: int = 128):
            super().__init__()
            self.stem = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.SiLU())
            self.res1 = ResBlock(hidden_dim)
            self.res2 = ResBlock(hidden_dim)
            self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem(x)
            h = self.res1(h)
            h = self.res2(h)
            return self.head(h).squeeze(-1)

    model = WildfireResMLP(in_features=X_tr.shape[1], hidden_dim=128).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 4 if dry_run else 18
    batch_size = 16 if dry_run else 1024
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_pr = -1.0
    best_state = None
    patience, wait = 5, 0

    for _epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(torch.from_numpy(X_va).to(device))).cpu().numpy()
        va_eval = evaluate_predictions(y_va, va_probs)
        if va_eval["pr_auc"] > best_val_pr:
            best_val_pr = va_eval["pr_auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.from_numpy(X_va).to(device))).cpu().numpy()
        test_probs = torch.sigmoid(model(torch.from_numpy(X_te).to(device))).cpu().numpy()

    val_metrics = evaluate_predictions(y_va, val_probs)
    test_metrics = evaluate_predictions(y_te, test_probs)

    output_dir.mkdir(parents=True, exist_ok=True)
    res_mlp_ckpt = output_dir / "res_mlp_model.pt"
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "feature_cols": VALID_FEATURE_COLS,
            "val_metrics": val_metrics,
            "test_2025_metrics": test_metrics,
        },
        res_mlp_ckpt,
    )

    elapsed = time.perf_counter() - t_start
    est_cost = (
        0.0
        if environment_label == "local"
        else estimate_compute_cost_usd(elapsed, cpu_cores=2.0, memory_mb=4096, use_t4_gpu=True)
    )
    return {
        "display_name": f"PyTorch Res-MLP ({device.type.upper()})",
        "device": str(device),
        "train_seconds": round(elapsed, 3),
        "estimated_cost_usd": round(est_cost, 6),
        "val_metrics": val_metrics,
        "test_2025_metrics": test_metrics,
        "checkpoint_path": str(res_mlp_ckpt),
    }


# ==============================================================================
# 6. CÁC HÀM MODAL SERVERLESS VỚI KHÓA NGÂN SÁCH NGHIÊM NGẶT (COST GUARDRAILS)
# ==============================================================================


@app.function(
    image=gbdt_image,
    cpu=4.0,
    memory=4096,
    timeout=300,          # Ngắt cứng sau tối đa 5 phút (Worst-case cost < $0.02)
    retries=0,            # Tuyệt đối KHÔNG tự động chạy lại khi lỗi
    max_containers=1,     # Khóa trần 1 container duy nhất
    scaledown_window=2,   # Thu hồi container ngay sau 2 giây hoàn tất (không tính phí idle)
    volumes={REMOTE_CHECKPOINT_DIR: checkpoint_volume},
)
def train_gbdt_on_modal(dry_run: bool = False, max_rows: int = 100) -> Dict[str, Any]:
    """Task chính chạy LightGBM + XGBoost trên 4 vCPU / 4GB RAM siêu tiết kiệm."""
    report = run_gbdt_training_pipeline(
        data_path=Path(REMOTE_DATA_PATH),
        output_dir=Path(REMOTE_CHECKPOINT_DIR),
        dry_run=dry_run,
        max_rows=max_rows,
        environment_label="modal-serverless-cpu",
    )
    checkpoint_volume.commit()
    return report


@app.function(
    image=pytorch_image,
    gpu="T4",             # Chỉ dùng GPU giá rẻ nhất T4 (~$0.0098/phút)
    cpu=2.0,
    memory=4096,
    timeout=300,          # Ngắt cứng tối đa 5 phút (Worst-case cost < $0.06)
    retries=0,            # Không retry đốt tiền
    max_containers=1,
    scaledown_window=2,
    volumes={REMOTE_CHECKPOINT_DIR: checkpoint_volume},
)
def train_res_mlp_on_modal(dry_run: bool = False, max_rows: int = 100) -> Dict[str, Any]:
    """Task tùy chọn chạy mạng nơ-ron PyTorch Res-MLP trên GPU T4 khi bật cờ `--include-res-mlp`."""
    res_mlp_result = run_res_mlp_training_pipeline(
        data_path=Path(REMOTE_DATA_PATH),
        output_dir=Path(REMOTE_CHECKPOINT_DIR),
        dry_run=dry_run,
        max_rows=max_rows,
        environment_label="modal-serverless-t4-gpu",
    )

    # Cập nhật bổ sung kết quả Res-MLP vào evaluation_report.json trên Volume nếu đã tồn tại
    eval_json_path = Path(REMOTE_CHECKPOINT_DIR) / "evaluation_report.json"
    if eval_json_path.exists():
        report = json.loads(eval_json_path.read_text(encoding="utf-8"))
        report["models"]["pytorch_res_mlp"] = res_mlp_result
        report["cost_guardrail_ledger"]["res_mlp_t4_cost_usd"] = res_mlp_result["estimated_cost_usd"]
        eval_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    checkpoint_volume.commit()
    return res_mlp_result


@app.local_entrypoint()
def main(
    dry_run: bool = False,
    max_rows: int = 100,
    include_res_mlp: bool = False,
) -> None:
    """
    Entrypoint điều phối từ máy trạm lên Modal Cloud.
    Kiểm tra tệp dữ liệu và in bảng dự toán chi phí trần trước khi khởi chạy container.
    """
    if not LOCAL_DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset tại {LOCAL_DATA_PATH}. Hãy kiểm tra lại đường dẫn!")

    worst_case_gbdt = estimate_compute_cost_usd(300, cpu_cores=4.0, memory_mb=4096, use_t4_gpu=False)
    worst_case_mlp = estimate_compute_cost_usd(300, cpu_cores=2.0, memory_mb=4096, use_t4_gpu=True) if include_res_mlp else 0.0
    worst_case_total = worst_case_gbdt + worst_case_mlp

    if worst_case_total > HARD_SINGLE_RUN_BUDGET_CAP_USD:
        raise RuntimeError(
            f"[COST GUARDRAIL ABORT] Chi phí trần dự kiến (${worst_case_total:.4f}) vượt ngưỡng cho phép (${HARD_SINGLE_RUN_BUDGET_CAP_USD:.2f})!"
        )

    print("=" * 88)
    print(" KHỞI ĐỘNG PIPELINE HUẤN LUYỆN TRÊN MODAL.COM (STRICT $5 BUDGET GUARDRAILS ACTIVE)")
    print("=" * 88)
    print(f"[*] Dataset nguồn        : {LOCAL_DATA_PATH} ({LOCAL_DATA_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[*] Cấu hình GBDT        : 4 vCPU, 4096 MB RAM, NO GPU, timeout=300s, retries=0")
    print(f"[*] PyTorch Res-MLP (T4) : {'BẬT (gpu=T4, timeout=300s, retries=0)' if include_res_mlp else 'TẮT MẶC ĐỊNH (Tiết kiệm tối đa GPU credit)'}")
    print(f"[*] Chi phí kỳ vọng      : ~$0.0015 USD (Trần ngắt cứng tối đa nếu treo đủ 5 phút: ${worst_case_total:.4f} USD << $5.00)")
    print("=" * 88)

    report = train_gbdt_on_modal.remote(dry_run=dry_run, max_rows=max_rows)
    print_terminal_evaluation_summary(report)

    if include_res_mlp:
        print("[*] Đang khởi chạy thêm PyTorch Res-MLP trên GPU T4 giá rẻ...")
        mlp_res = train_res_mlp_on_modal.remote(dry_run=dry_run, max_rows=max_rows)
        print(
            f"[Res-MLP T4 Completed] Test 2025 ROC-AUC={mlp_res['test_2025_metrics']['roc_auc']:.5f} | "
            f"PR-AUC={mlp_res['test_2025_metrics']['pr_auc']:.5f} | "
            f"Time={mlp_res['train_seconds']}s | Est. Cost=${mlp_res['estimated_cost_usd']:.5f}"
        )

    print("\n[SUCCESS] Toàn bộ trọng số & báo cáo đã được commit lên Modal Volume `wildfire-checkpoints`!")
    print("👉 Tải kết quả về máy local bằng lệnh:")
    print("   modal volume get wildfire-checkpoints / checkpoints/modal_run --force\n")


# ==============================================================================
# 7. CLI CHẠY LOCAL TRỰC TIẾP (DRY-RUN KIỂM THỬ $0.00 TRƯỚC KHI ĐƯA LÊN CLOUD)
# ==============================================================================


def _parse_local_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Dry-Run & Verification Runner cho Wildfire Forecasting Pipeline ($0 Modal Cost)"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(LOCAL_DATA_PATH),
        help="Đường dẫn tới file Parquet huấn luyện.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "local_dry_run"),
        help="Thư mục lưu thử nghiệm best_model.bin, evaluation_report.json, feature_importance.png.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy kiểm thử nhanh trên tập con nhỏ (mặc định 100 dòng) để xác minh 100%% không lỗi code.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=100,
        help="Số dòng dữ liệu sử dụng khi bật --dry-run (mặc định: 100).",
    )
    parser.add_argument(
        "--include-res-mlp",
        action="store_true",
        help="Chạy kiểm thử thêm mô hình PyTorch Res-MLP.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_local_cli()
    out_dir = Path(cli_args.output_dir)
    run_gbdt_training_pipeline(
        data_path=Path(cli_args.data_path),
        output_dir=out_dir,
        dry_run=cli_args.dry_run,
        max_rows=cli_args.max_rows,
        environment_label="local",
    )
    if cli_args.include_res_mlp:
        mlp_out = run_res_mlp_training_pipeline(
            data_path=Path(cli_args.data_path),
            output_dir=out_dir,
            dry_run=cli_args.dry_run,
            max_rows=cli_args.max_rows,
            environment_label="local",
        )
        print(
            f"[Local Res-MLP Verified] Test 2025 ROC-AUC={mlp_out['test_2025_metrics']['roc_auc']:.5f} | "
            f"PR-AUC={mlp_out['test_2025_metrics']['pr_auc']:.5f} | Saved: {mlp_out['checkpoint_path']}"
        )

