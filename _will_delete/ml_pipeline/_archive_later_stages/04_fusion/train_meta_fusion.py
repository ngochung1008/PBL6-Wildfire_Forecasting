"""ml_pipeline/04_fusion/train_meta_fusion.py
------------------------------------------
Huấn luyện Tầng Trọng tài Hợp nhất Đa Mô hình (Model 5: Spatial-Masked Stacking Meta-Learner).
Kết hợp đầu ra từ 4 nhánh độc lập:
1. Forest Mask (`forest_density`) + Luật phủ quyết Forest Veto (< 0.20).
2. Smoke Detection (`smoke_prob`).
3. Thermal Anomaly (`thermal_anomaly_score`) + Temporal Persistence.
4. Weather Risk (`weather_risk_prob`).

Chạy độc lập qua CLI:
    python -m ml_pipeline.04_fusion.train_meta_fusion
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ml_pipeline.core.config.settings import (
    FOREST_SEG_DATA_DIR,
    MODEL_ARTIFACT_DIRS,
    REPORTS_DIR,
    SYNCED_DATA_DIR,
)
from ml_pipeline.fusion.meta_fusion import SpatialMaskedMetaLearner
from ml_pipeline.fusion.evaluate_multimodal import assemble_split_fusion_frame, run_multimodal_evaluation


def train_and_save_meta_fusion(
    forest_veto_threshold: float = 0.20,
    out_path: Path | None = None,
) -> dict[str, object]:
    """Huấn luyện Meta-Learner OOF trên Val 2024 và đánh giá đối chứng Test 2025."""
    fm_df = pd.read_parquet(FOREST_SEG_DATA_DIR / "forest_mask_grid.parquet")
    w_val = pd.read_parquet(MODEL_ARTIFACT_DIRS["weather_risk"] / "weather_preds_val2024.parquet")
    t_val = pd.read_parquet(MODEL_ARTIFACT_DIRS["thermal_anom"] / "thermal_scores_val2024.parquet")

    smoke_daily = None
    smoke_10m_path = SYNCED_DATA_DIR / "smoke_10m.parquet"
    if smoke_10m_path.is_file():
        from ml_pipeline.sync.temporal_aligner import aggregate_10m_to_daily

        s10 = pd.read_parquet(smoke_10m_path)
        if not s10.empty:
            smoke_daily = aggregate_10m_to_daily(s10, value_cols=["smoke_prob"], agg_funcs={"smoke_prob": "max"})

    val_frame = assemble_split_fusion_frame("val_2024", w_val, fm_df, t_val, smoke_daily)
    meta = SpatialMaskedMetaLearner.fit_on_val_oof(
        val_frame,
        label_col="label_clean",
        forest_veto_threshold=forest_veto_threshold,
    )
    target = out_path or (MODEL_ARTIFACT_DIRS["fusion"] / "meta_fusion.pkl")
    meta.save(target)
    report = run_multimodal_evaluation(reports_dir=REPORTS_DIR)
    return {"saved_to": str(target), "optimal_threshold": meta.optimal_threshold, "report": report}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Spatial-Masked Meta-Fusion Learner")
    parser.add_argument("--forest-veto", type=float, default=0.20)
    args = parser.parse_args()
    res = train_and_save_meta_fusion(forest_veto_threshold=args.forest_veto)
    print(f"[Meta-Fusion] Saved to {res['saved_to']} | optimal_threshold={res['optimal_threshold']}")


if __name__ == "__main__":
    main()
