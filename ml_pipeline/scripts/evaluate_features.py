"""Đánh giá đặc trưng bằng dữ liệu, theo quy trình trong docs/FEATURE_EVALUATION.md.

Đầu vào là bảng ô-ngày đầy đủ (không lấy mẫu ở tập validation), có cột `date`, nhãn và các đặc trưng.
Script chỉ dùng dữ liệu đến --val-end nên năm test không tham gia việc chọn đặc trưng.

    python scripts/evaluate_features.py --data data/processed/features.parquet

Kết quả trong --out-dir:
    univariate.csv        Khả năng phân biệt của từng đặc trưng riêng lẻ
    collinear_pairs.csv   Các cặp đặc trưng gần như trùng thông tin
    group_addition.csv    Mức tăng PR-AUC khi thêm từng nhóm vào baseline
    permutation.csv       Mức giảm PR-AUC khi xáo trộn từng đặc trưng
    summary.json          Danh sách đặc trưng được chọn và điểm trên validation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline.core.config.settings import DATA_REPORTS_DIR

BASELINE_GROUP = "baseline_mua_vi_tri"
FEATURE_GROUPS: dict[str, list[str]] = {
    BASELINE_GROUP: ["sin_doy", "cos_doy", "forest_ratio", "forest_ratio_vn", "cropland_ratio", "grass_ratio", "urban_ratio", "water_ratio", "elevation_mean", "elevation_std", "slope_mean"],
    "thoi_tiet_du_bao": ["t2m_max", "t2m_mean", "t2m_min", "rh_min", "rh_mean", "vpd_max", "wind_max", "wind_mean", "gust_max", "rain_24h"],
    "kho_han_tich_luy": ["rain_7d", "rain_30d", "dry_days", "t2m_max_7d", "vpd_max_7d", "soilw_mean"],
    "chi_so_fwi": ["ffmc", "dmc", "dc", "isi", "bui", "fwi"],
    "may_buc_xa": ["tcdc_mean", "dswrf_mean"],
    "con_nguoi": ["population_density", "road_density"],
    "lich_su_khi_hau": ["fire_climatology"],
    # Chỉ để đo giá trị của dữ liệu cháy gần thời gian thực. GFA có độ trễ nhiều tháng nên không đưa vào danh sách chọn.
    "chay_gan_day_tham_khao": ["fires_prev_7d"],
}
# Không chọn dù có ích, vì không có dữ liệu này lúc phát dự báo thật
REFERENCE_ONLY = {"chay_gan_day_tham_khao"}


def load_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def split_by_time(df: pd.DataFrame, train_end: str, val_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(df["date"])
    train = df[dates <= pd.Timestamp(train_end)]
    val = df[(dates > pd.Timestamp(train_end)) & (dates <= pd.Timestamp(val_end))]
    if train.empty or val.empty:
        raise ValueError("Tập train hoặc validation rỗng. Kiểm tra --train-end và --val-end.")
    return train, val


def univariate_scores(val: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    """Đo trên validation. Lấy max(AUC, 1-AUC) cho hướng, vì đặc trưng có thể tỉ lệ nghịch với cháy."""
    base_rate = float(val[target].mean())
    rows = []
    for feature in features:
        valid = val[feature].notna()
        y, x = val.loc[valid, target], val.loc[valid, feature]
        if y.nunique() < 2 or x.nunique() < 2:
            rows.append({"feature": feature, "coverage": float(valid.mean()), "roc_auc": np.nan, "direction": "", "pr_auc": np.nan, "lift": np.nan})
            continue
        auc = float(roc_auc_score(y, x))
        positive = auc >= 0.5
        pr_auc = float(average_precision_score(y, x if positive else -x))
        rows.append(
            {
                "feature": feature,
                "coverage": round(float(valid.mean()), 4),
                "roc_auc": round(max(auc, 1 - auc), 4),
                "direction": "+" if positive else "-",
                "pr_auc": round(pr_auc, 4),
                "lift": round(pr_auc / base_rate, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False)


def collinear_pairs(train: pd.DataFrame, features: list[str], threshold: float = 0.9) -> pd.DataFrame:
    corr = train[features].corr(method="spearman").abs()
    rows = [
        {"a": a, "b": b, "spearman_abs": round(float(corr.loc[a, b]), 3)}
        for i, a in enumerate(features)
        for b in features[i + 1 :]
        if corr.loc[a, b] >= threshold
    ]
    return pd.DataFrame(rows, columns=["a", "b", "spearman_abs"]).sort_values("spearman_abs", ascending=False)


def fit_predict(train: pd.DataFrame, val: pd.DataFrame, features: list[str], target: str, seed: int) -> np.ndarray:
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, early_stopping=False, random_state=seed)
    model.fit(train[features], train[target])
    return model.predict_proba(val[features])[:, 1]


def bootstrap_delta(y: np.ndarray, base: np.ndarray, candidate: np.ndarray, dates: np.ndarray, rounds: int, seed: int) -> tuple[float, float]:
    """Khoảng tin cậy 95% của mức tăng PR-AUC, lấy mẫu lại theo ngày vì các ô cùng ngày tương quan mạnh."""
    rng = np.random.default_rng(seed)
    unique_dates, inverse = np.unique(dates, return_inverse=True)
    by_date = [np.flatnonzero(inverse == i) for i in range(len(unique_dates))]
    deltas = []
    for _ in range(rounds):
        picks = rng.integers(0, len(by_date), len(by_date))
        idx = np.concatenate([by_date[i] for i in picks])
        if y[idx].min() == y[idx].max():
            continue
        deltas.append(average_precision_score(y[idx], candidate[idx]) - average_precision_score(y[idx], base[idx]))
    low, high = np.percentile(deltas, [2.5, 97.5])
    return float(low), float(high)


def group_addition(
    train: pd.DataFrame,
    val: pd.DataFrame,
    groups: dict[str, list[str]],
    target: str,
    rounds: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Thêm từng nhóm vào baseline. Một nhóm chỉ được chọn khi cận dưới khoảng tin cậy lớn hơn 0."""
    base_features = groups[BASELINE_GROUP]
    y = val[target].to_numpy()
    dates = pd.to_datetime(val["date"]).to_numpy()
    base_pred = fit_predict(train, val, base_features, target, seed)
    base_pr = float(average_precision_score(y, base_pred))
    rows = [{"group": BASELINE_GROUP, "n_features": len(base_features), "pr_auc": round(base_pr, 4), "delta": 0.0, "ci_low": np.nan, "ci_high": np.nan, "keep": True}]
    for name, features in groups.items():
        if name == BASELINE_GROUP:
            continue
        pred = fit_predict(train, val, base_features + features, target, seed)
        pr = float(average_precision_score(y, pred))
        low, high = bootstrap_delta(y, base_pred, pred, dates, rounds, seed)
        rows.append({"group": name, "n_features": len(features), "pr_auc": round(pr, 4), "delta": round(pr - base_pr, 4), "ci_low": round(low, 4), "ci_high": round(high, 4), "keep": low > 0})
    return pd.DataFrame(rows)


def permutation_importance(
    train: pd.DataFrame,
    val: pd.DataFrame,
    features: list[str],
    target: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Mức giảm PR-AUC khi xáo trộn một đặc trưng. Xáo theo ngày để giữ tương quan giữa các ô cùng ngày."""
    y = val[target].to_numpy()
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, early_stopping=False, random_state=seed)
    model.fit(train[features], train[target])
    base = float(average_precision_score(y, model.predict_proba(val[features])[:, 1]))
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(val["date"]).to_numpy()
    unique = np.unique(dates)
    positions = np.searchsorted(unique, dates)
    rows = []
    for feature in features:
        drops = []
        for _ in range(3):
            mapping = rng.permutation(len(unique))
            shuffled = val[features].copy()
            # Lấy giá trị cùng ô của một ngày khác. Cần val được sắp theo ngày, ô và đủ ô mỗi ngày.
            table = val.pivot_table(index="date", columns="grid_id", values=feature, aggfunc="first", dropna=False)
            lookup = table.to_numpy()[mapping[positions], table.columns.get_indexer(val["grid_id"])]
            shuffled[feature] = lookup
            drops.append(base - float(average_precision_score(y, model.predict_proba(shuffled)[:, 1])))
        rows.append({"feature": feature, "importance": round(float(np.mean(drops)), 5), "std": round(float(np.std(drops)), 5)})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def choose_features(groups: dict[str, list[str]], added: pd.DataFrame, importance: pd.DataFrame, pairs: pd.DataFrame) -> list[str]:
    """Giữ nhóm vượt baseline, bỏ đặc trưng không có đóng góp, rồi trong cặp trùng lặp giữ đặc trưng quan trọng hơn."""
    keep_groups = [g for g, keep in zip(added["group"], added["keep"]) if keep and g not in REFERENCE_ONLY]
    candidates = [f for g in keep_groups for f in groups[g]]
    score = importance.set_index("feature")["importance"].to_dict()
    selected = {f for f in candidates if score.get(f, 0.0) > 0}
    for _, row in pairs.sort_values("spearman_abs", ascending=False).iterrows():
        a, b = row["a"], row["b"]
        if a in selected and b in selected:
            selected.discard(a if score.get(a, 0.0) < score.get(b, 0.0) else b)
    return [f for f in candidates if f in selected]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--target", default="fire_label")
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--val-end", default="2024-12-31")
    parser.add_argument("--bootstrap-rounds", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=DATA_REPORTS_DIR / "feature_evaluation")
    args = parser.parse_args()

    df = load_table(args.data)
    train, val = split_by_time(df, args.train_end, args.val_end)
    if val["date"].max() > args.val_end:
        raise SystemExit("Tập đánh giá chứa dữ liệu sau val-end.")

    groups = {}
    for name, features in FEATURE_GROUPS.items():
        present = [feature for feature in features if feature in df.columns]
        missing = sorted(set(features) - set(present))
        if missing:
            print(f"[{name}] chưa có cột: {missing}")
        if present:
            groups[name] = present
    if BASELINE_GROUP not in groups:
        raise SystemExit("Thiếu toàn bộ cột baseline, không thể so sánh.")
    all_features = [feature for features in groups.values() for feature in features]
    usable = [f for name, fs in groups.items() if name not in REFERENCE_ONLY for f in fs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    uni = univariate_scores(val, all_features, args.target)
    pairs = collinear_pairs(train, usable)
    added = group_addition(train, val, groups, args.target, args.bootstrap_rounds)
    importance = permutation_importance(train, val, usable, args.target)
    selected = choose_features(groups, added, importance, pairs)

    uni.to_csv(args.out_dir / "univariate.csv", index=False)
    pairs.to_csv(args.out_dir / "collinear_pairs.csv", index=False)
    added.to_csv(args.out_dir / "group_addition.csv", index=False)
    importance.to_csv(args.out_dir / "permutation.csv", index=False)

    y = val[args.target].to_numpy()
    baseline_pred = fit_predict(train, val, groups[BASELINE_GROUP], args.target, 42)
    selected_pred = fit_predict(train, val, selected, args.target, 42)
    summary = {
        "train_rows": len(train),
        "val_rows": len(val),
        "train_dates": [train["date"].min(), train["date"].max()],
        "val_dates": [val["date"].min(), val["date"].max()],
        "train_positive_rate": float(train[args.target].mean()),
        "val_positive_rate": float(val[args.target].mean()),
        "baseline_val_pr_auc": float(average_precision_score(y, baseline_pred)),
        "baseline_val_roc_auc": float(roc_auc_score(y, baseline_pred)),
        "selected_val_pr_auc": float(average_precision_score(y, selected_pred)),
        "selected_val_roc_auc": float(roc_auc_score(y, selected_pred)),
        "selected_features": selected,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"Train: {len(train):,} dòng, validation: {len(val):,} dòng, tỷ lệ nhãn validation: {val[args.target].mean():.4f}")
    print(added.to_string(index=False))
    print(importance.head(20).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\nĐã ghi kết quả vào {args.out_dir}")


if __name__ == "__main__":
    main()
