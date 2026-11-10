"""Lọc feature bằng dữ liệu, rồi so sánh cách dùng nhãn phụ.

Chỉ dùng 2021-2023. Năm 2024, 2025 không tham gia để còn làm validation và test sau này.
Đánh giá bằng leave-one-year-out: train 2 năm, đo trên năm còn lại, lặp cho 2021, 2022, 2023.
Thước đo chính là PR-AUC trên nhãn chính, vì nhãn dương chỉ khoảng 3%.

Bước 1  Chất lượng: bỏ feature thiếu trên 20% dòng, hoặc một giá trị chiếm trên 99% dòng.
Bước 2  Từng feature riêng: ROC-AUC theo từng năm, ghi hướng và độ ổn định giữa các năm.
Bước 3  Trùng thông tin: cặp |Spearman| từ 0,9 thì giữ feature có ROC-AUC riêng cao hơn.
Bước 4  Loại dần: mỗi vòng train lại, đo mức giảm PR-AUC khi xáo trộn từng feature trên năm giữ lại,
        bỏ feature đóng góp ít nhất. Chọn bộ nhỏ nhất có PR-AUC không kém bộ tốt nhất quá 1 sai số chuẩn
        (sai số chuẩn ước bằng bootstrap theo ngày trên chênh lệch có cặp).
Bước 5  Nhãn phụ: với bộ feature đã chọn, train bằng từng cách dùng nhãn phụ, đo trên nhãn chính.

    python scripts/select_features.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURES_CANDIDATES_PATH, LABELS_PATH, FEATURE_SELECTION_DIR

OUT_DIR = FEATURE_SELECTION_DIR
YEARS = ("2021", "2022", "2023")
MAX_MISSING = 0.20
MAX_DOMINANT = 0.99
MAX_CORR = 0.90
NEG_FRACTION = 0.3  # Lấy 30% dòng âm khi train cho nhanh, cố định để mọi bộ feature so trên cùng mẫu
BOOTSTRAP = 200
SEED = 42

GROUPS = {
    "Thời tiết dự báo": ["t2m_max", "t2m_mean", "t2m_min", "t2m_range", "rh_min", "rh_mean", "vpd_max", "vpd_mean", "wind_max", "wind_mean", "u10_mean", "v10_mean", "gust_max", "rain_24h", "soilw", "tcdc_mean", "dswrf"],
    "Khô hạn tích lũy": ["rain_3d", "rain_7d", "rain_14d", "rain_30d", "dry_days", "t2m_max_7d", "vpd_max_7d", "rh_min_7d", "soilw_change_7d"],
    "Chỉ số FWI": ["ffmc", "dmc", "dc", "isi", "bui", "fwi"],
    "Thực vật": ["ndvi_forest", "evi_forest", "ndvi_all", "ndvi_change", "ndvi_age"],
    "Khí hậu": ["oni", "gfa_climatology"],
    "Lịch sử cháy": ["fire_prev_1d", "fire_prev_7d", "fire_prev_30d", "nonforest_fire_prev_7d", "days_since_fire"],
    "Mùa": ["sin_doy", "cos_doy"],
    "Vị trí, địa hình, lớp phủ": [
        "lat_center", "lon_center", "elevation_mean", "elevation_std", "slope_mean", "tree_ratio", "shrub_ratio", "grass_ratio", "crop_ratio",
        "urban_ratio", "bare_ratio", "water_ratio", "wetland_ratio", "mangrove_ratio", "tree_cover_mean", "forest30_ratio",
        "forest_loss_ratio_2001_2020", "forest_loss_ratio_2016_2020", "vietnam_fraction",
    ],
    "Con người": ["population_density", "road_density"],
}
GROUP_OF = {feature: group for group, features in GROUPS.items() for feature in features}

LABEL_VARIANTS = {
    "Chỉ nhãn chính": lambda t: (t["label"], np.ones(len(t), bool)),
    "Thêm GFA": lambda t: (np.maximum(t["label"], t["label_gfa"]), np.ones(len(t), bool)),
    "Thêm MODIS tin cậy thấp": lambda t: (np.maximum(t["label"], t["label_lowconf"]), np.ones(len(t), bool)),
    "Bỏ dòng chỉ có tin cậy thấp": lambda t: (t["label"], (t["label_lowconf"] == 0).to_numpy()),
    "Thêm cháy ngoài rừng": lambda t: (np.maximum(t["label"], t["label_nonforest"]), np.ones(len(t), bool)),
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load() -> pd.DataFrame:
    features = pd.read_parquet(FEATURES_CANDIDATES_PATH)
    labels = pd.read_parquet(LABELS_PATH)
    table = features.merge(labels, on=["grid_id", "date"], how="inner")
    table = table[table["label"].notna() & table["date"].str[:4].isin(YEARS)].reset_index(drop=True)
    table["year"] = table["date"].str[:4]
    return table


def quality(table: pd.DataFrame, candidates: list[str]) -> pd.DataFrame:
    rows = []
    for feature in candidates:
        values = table[feature]
        missing = float(values.isna().mean())
        dominant = float(values.value_counts(normalize=True, dropna=True).iloc[0]) if values.notna().any() else 1.0
        reason = "thiếu nhiều" if missing > MAX_MISSING else "gần như không đổi" if dominant > MAX_DOMINANT else ""
        rows.append({"feature": feature, "group": GROUP_OF[feature], "missing": round(missing, 4), "dominant_share": round(dominant, 4), "drop_reason": reason})
    return pd.DataFrame(rows)


def univariate(table: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        row = {"feature": feature, "group": GROUP_OF[feature]}
        aucs = []
        for year in ("all",) + YEARS:
            part = table if year == "all" else table[table["year"] == year]
            valid = part[feature].notna()
            auc = roc_auc_score(part.loc[valid, "label"], part.loc[valid, feature])
            row[f"auc_{year}"] = round(float(auc), 4)
            if year != "all":
                aucs.append(auc)
        row["strength"] = round(abs(row["auc_all"] - 0.5) + 0.5, 4)
        row["direction"] = "+" if row["auc_all"] >= 0.5 else "-"
        row["stable"] = bool(all(a >= 0.5 for a in aucs) or all(a <= 0.5 for a in aucs))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("strength", ascending=False, ignore_index=True)


def redundancy(table: pd.DataFrame, ranked: list[str]) -> tuple[list[str], pd.DataFrame]:
    sample = table[ranked].sample(min(len(table), 300_000), random_state=SEED)
    corr = sample.corr(method="spearman").abs()
    kept: list[str] = []
    rows = []
    for feature in ranked:
        partner = next((k for k in kept if corr.loc[feature, k] >= MAX_CORR), None)
        if partner is None:
            kept.append(feature)
        else:
            rows.append({"dropped": feature, "kept": partner, "spearman_abs": round(float(corr.loc[feature, partner]), 3)})
    return kept, pd.DataFrame(rows, columns=["dropped", "kept", "spearman_abs"])


class Folds:
    """Ba fold leave-one-year-out, giữ sẵn chỉ số dòng và mẫu dòng âm cố định."""

    def __init__(self, table: pd.DataFrame):
        rng = np.random.default_rng(SEED)
        self.table = table
        keep_negative = rng.random(len(table)) < NEG_FRACTION
        self.items = []
        for year in YEARS:
            test = np.flatnonzero(table["year"].to_numpy() == year)
            train = np.flatnonzero((table["year"].to_numpy() != year) & ((table["label"].to_numpy() == 1) | keep_negative))
            dates = table["date"].to_numpy()[test]
            _, day_index = np.unique(dates, return_inverse=True)
            self.items.append({"year": year, "train": train, "test": test, "day": day_index})

    def model(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, early_stopping=False, random_state=SEED
        )

    def run(self, features: list[str], target: np.ndarray | None = None, mask: np.ndarray | None = None, importance: bool = False) -> dict:
        X = self.table[features].to_numpy(np.float32)
        y_main = self.table["label"].to_numpy()
        y_train = y_main if target is None else np.asarray(target)
        result = {"scores": [], "preds": [], "importance": np.zeros(len(features))}
        rng = np.random.default_rng(SEED)
        for fold in self.items:
            train = fold["train"] if mask is None else fold["train"][mask[fold["train"]]]
            model = self.model().fit(X[train], y_train[train])
            test_X, y = X[fold["test"]], y_main[fold["test"]]
            pred = model.predict_proba(test_X)[:, 1]
            base = average_precision_score(y, pred)
            result["scores"].append(base)
            result["preds"].append(pred.astype(np.float32))
            if importance:
                for j in range(len(features)):
                    shuffled = test_X.copy()
                    shuffled[:, j] = rng.permutation(shuffled[:, j])
                    result["importance"][j] += (base - average_precision_score(y, model.predict_proba(shuffled)[:, 1])) / len(self.items)
        result["mean"] = float(np.mean(result["scores"]))
        return result

    def paired_se(self, preds_a: list[np.ndarray], preds_b: list[np.ndarray]) -> tuple[float, float, float]:
        """Chênh lệch PR-AUC trung bình (a - b), sai số chuẩn và cận dưới 95%, bootstrap theo ngày trong từng năm."""
        rng = np.random.default_rng(SEED)
        y_all = self.table["label"].to_numpy()
        deltas = []
        for _ in range(BOOTSTRAP):
            fold_delta = []
            for fold, a, b in zip(self.items, preds_a, preds_b):
                n_days = fold["day"].max() + 1
                weight = np.bincount(rng.integers(0, n_days, n_days), minlength=n_days)[fold["day"]]
                y = y_all[fold["test"]]
                fold_delta.append(average_precision_score(y, a, sample_weight=weight) - average_precision_score(y, b, sample_weight=weight))
            deltas.append(np.mean(fold_delta))
        deltas = np.asarray(deltas)
        return float(deltas.mean()), float(deltas.std()), float(np.percentile(deltas, 2.5))


def next_features(step: dict) -> list[str]:
    current = step["features"]
    order = sorted(current, key=lambda f: step["importance"][f])
    n_drop = max(1, round(len(current) * 0.1)) if len(current) > 20 else 1
    return [f for f in current if f not in set(order[:n_drop])]


def eliminate(folds: Folds, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    # Lưu từng vòng để chạy lại thì đi tiếp từ vòng cuối, không phải làm lại từ đầu
    cache = OUT_DIR / "elimination_cache.pkl"
    steps = pd.read_pickle(cache) if cache.exists() else []
    if steps and steps[0]["features"] != list(features):
        log("Bộ feature đầu vào đã đổi, bỏ kết quả loại dần cũ")
        steps = []
    if steps:
        log(f"Đi tiếp từ vòng {steps[-1]['n']} feature")
    current = next_features(steps[-1]) if steps and steps[-1]["n"] > 1 else ([] if steps else list(features))
    while current:
        result = folds.run(current, importance=len(current) > 1)
        steps.append({"n": len(current), "features": list(current), "mean": result["mean"], "scores": result["scores"], "preds": result["preds"], "importance": dict(zip(current, result["importance"]))})
        pd.to_pickle(steps, cache)
        log(f"{len(current)} feature: PR-AUC {result['mean']:.4f} ({', '.join(f'{s:.3f}' for s in result['scores'])})")
        if len(current) == 1:
            break
        current = next_features(steps[-1])

    best = max(steps, key=lambda s: s["mean"])
    rows = []
    for step in steps:
        delta, se, low = folds.paired_se(step["preds"], best["preds"]) if step is not best else (0.0, 0.0, 0.0)
        step.update(delta=delta, se=se)
        rows.append({"n_features": step["n"], "pr_auc": round(step["mean"], 4), **{f"pr_auc_{y}": round(s, 4) for y, s in zip(YEARS, step["scores"])}, "delta_vs_best": round(delta, 4), "se": round(se, 4)})
    best_se = max((s["se"] for s in steps if s is not best), default=0.0)
    eligible = [s for s in steps if s["delta"] >= -s["se"]]
    chosen = min(eligible, key=lambda s: s["n"])
    table = pd.DataFrame(rows)
    table["chosen"] = table["n_features"] == chosen["n"]
    table["best"] = table["n_features"] == best["n"]
    removed_order = []
    for previous, nxt in zip(steps, steps[1:]):
        removed_order += [f for f in previous["features"] if f not in nxt["features"]]
    removed_order += steps[-1]["features"]
    importance = pd.DataFrame({"feature": chosen["features"], "importance": [chosen["importance"].get(f, np.nan) for f in chosen["features"]]})
    log(f"Bộ tốt nhất {best['n']} feature, chọn {chosen['n']} feature (sai số chuẩn lớn nhất {best_se:.4f})")
    return table, chosen["features"], importance, removed_order


def group_ablation(folds: Folds, selected: list[str], full_result: dict) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        inside = [f for f in selected if GROUP_OF[f] == group]
        if not inside:
            continue
        rest = [f for f in selected if f not in inside]
        result = folds.run(rest)
        delta, se, low = folds.paired_se(result["preds"], full_result["preds"])
        rows.append({"group": group, "features": ", ".join(inside), "pr_auc_without": round(result["mean"], 4), "delta": round(delta, 4), "ci_low": round(low, 4), "ci_high": round(delta + 1.96 * se, 4)})
        log(f"Bỏ nhóm {group}: PR-AUC {result['mean']:.4f}")
    return pd.DataFrame(rows).sort_values("delta", ignore_index=True)


def label_variants(folds: Folds, selected: list[str], base_result: dict) -> pd.DataFrame:
    rows = []
    table = folds.table
    for name, make in LABEL_VARIANTS.items():
        target, mask = make(table)
        result = base_result if name == "Chỉ nhãn chính" else folds.run(selected, target=np.asarray(target), mask=mask)
        delta, se, low = folds.paired_se(result["preds"], base_result["preds"]) if result is not base_result else (0.0, 0.0, 0.0)
        positives = float(np.asarray(target)[mask].mean())
        rows.append({"variant": name, "train_positive_rate": round(positives, 4), "pr_auc": round(result["mean"], 4), **{f"pr_auc_{y}": round(s, 4) for y, s in zip(YEARS, result["scores"])}, "delta": round(delta, 4), "ci_low": round(low, 4), "better": bool(low > 0)})
        log(f"Nhãn {name}: PR-AUC {result['mean']:.4f}, chênh {delta:+.4f}, cận dưới {low:+.4f}")
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = load()
    candidates = [f for group in GROUPS.values() for f in group]
    missing = sorted(set(candidates) - set(table.columns))
    if missing:
        raise SystemExit(f"Thiếu cột: {missing}")
    log(f"{len(table):,} dòng 2021-2023, tỷ lệ nhãn {table['label'].mean():.4f}, {len(candidates)} feature ứng viên")

    q = quality(table, candidates)
    q.to_csv(OUT_DIR / "1_quality.csv", index=False)
    passed = q.loc[q["drop_reason"] == "", "feature"].tolist()
    log(f"Bước 1: còn {len(passed)}, bỏ {q.loc[q['drop_reason'] != '', 'feature'].tolist()}")

    uni = univariate(table, passed)
    uni.to_csv(OUT_DIR / "2_univariate.csv", index=False)
    log("Bước 2: xong ROC-AUC từng feature")

    kept, pairs = redundancy(table, uni["feature"].tolist())
    pairs.to_csv(OUT_DIR / "3_redundancy.csv", index=False)
    log(f"Bước 3: còn {len(kept)}, bỏ {pairs['dropped'].tolist()}")

    folds = Folds(table)
    steps, selected, importance, removed_order = eliminate(folds, kept)
    steps.to_csv(OUT_DIR / "4_elimination.csv", index=False)
    importance.sort_values("importance", ascending=False).to_csv(OUT_DIR / "4_importance.csv", index=False)

    full = folds.run(selected)
    groups = group_ablation(folds, selected, full)
    groups.to_csv(OUT_DIR / "5_group_ablation.csv", index=False)
    variants = label_variants(folds, selected, full)
    variants.to_csv(OUT_DIR / "6_label_variants.csv", index=False)

    summary = {
        "rows": len(table),
        "years": list(YEARS),
        "positive_rate": round(float(table["label"].mean()), 4),
        "n_candidates": len(candidates),
        "after_quality": len(passed),
        "after_redundancy": len(kept),
        "selected": selected,
        "elimination_order": removed_order,
        "selected_pr_auc": round(full["mean"], 4),
        "selected_pr_auc_by_year": dict(zip(YEARS, [round(s, 4) for s in full["scores"]])),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Chọn {len(selected)} feature: {selected}")


if __name__ == "__main__":
    main()
