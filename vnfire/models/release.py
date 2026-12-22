"""Champion / challenger on the validation year: for every logical model keep whichever release scores better.

After retraining, ``models/v4`` holds the challenger and ``models/v4_prev`` the release it replaces.
For each model (fire_core, fire_nwp, rain_core) the mean natural-distribution PR-AUC on 2024 over the leads both
releases were calibrated on is compared. The test period (2025 ->) is never used for this choice.
If the previous release wins, its booster file(s), calibrators, thresholds, feature names and validation report are
copied back into ``models/v4`` so the served release is the best one per model. Decisions go into meta.json.

    python -m vnfire.models.release            # compares models/v4 with models/v4_prev
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np

from vnfire.config import MODELS_V4

LOGICAL = ("fire_core", "fire_nwp", "rain_core")
PREV_DIR_NAME = "v4_prev"  # written by modal_apps/train_v4.py::snapshot before every retraining


def _files(meta: dict, model: str) -> list[str]:
    routes = meta.get("routes", {}).get(model)
    return [b for _, b in routes] if routes else [model]


def _val_score(meta: dict, model: str, leads: list[str]) -> float:
    return float(np.mean([meta["val_reports"][model][k]["pr_auc"] for k in leads]))


def select_against_prev(model_dir: Path = MODELS_V4, prev_dir: Path | None = None, margin: float = 0.0) -> dict:
    model_dir = Path(model_dir)
    prev_dir = Path(prev_dir) if prev_dir else model_dir.parent / PREV_DIR_NAME
    if not (prev_dir / "meta.json").is_file():
        print(f"[release] no previous release in {prev_dir} -> nothing to compare", flush=True)
        return {}
    new = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    old = json.loads((prev_dir / "meta.json").read_text(encoding="utf-8"))
    cal_new = joblib.load(model_dir / "calibrators.joblib")
    cal_old = joblib.load(prev_dir / "calibrators.joblib")
    decisions: dict = {}
    # v5: mô hình cháy được chọn bằng quy tắc thí nghiệm (reports/v5/EXPERIMENTS.md: đổi ~1% PR-AUC lấy recall miền Bắc,
    # giữ precision) nên không so lại thuần PR-AUC. VNFIRE_SELECT_MODELS giới hạn các mô hình đem so.
    import os

    only = [x for x in os.environ.get("VNFIRE_SELECT_MODELS", "").split(",") if x]
    for m in LOGICAL:
        if only and m not in only:
            decisions[m] = {"served": "new", "reason": "chọn theo quy tắc thí nghiệm v5 (reports/v5/EXPERIMENTS.md), không so PR-AUC"}
            print(f"[release] {m}: bỏ qua so sánh (VNFIRE_SELECT_MODELS={','.join(only)}) -> serve NEW", flush=True)
            continue
        if m not in new.get("val_reports", {}) or m not in old.get("val_reports", {}):
            continue
        leads = sorted(set(new["val_reports"][m]) & set(old["val_reports"][m]), key=int)
        if not leads:
            continue
        s_new, s_old = _val_score(new, m, leads), _val_score(old, m, leads)
        keep_prev = s_old > s_new + margin
        decisions[m] = {"prev_release": old.get("release", prev_dir.name), "val_leads": [int(k) for k in leads], "val_mean_pr_auc_new": round(s_new, 5),
                        "val_mean_pr_auc_prev": round(s_old, 5), "served": "prev" if keep_prev else "new",
                        "prev_dir": prev_dir.name}
        print(f"[release] {m}: val mean PR-AUC new={s_new:.5f} prev={s_old:.5f} -> serve {'PREV' if keep_prev else 'NEW'}",
              flush=True)
        if not keep_prev:
            continue
        # replace the challenger's artifacts of this model by the previous release's
        for f in _files(new, m):
            (model_dir / f"{f}.txt").unlink(missing_ok=True)
        for f in _files(old, m):
            shutil.copy2(prev_dir / f"{f}.txt", model_dir / f"{f}.txt")
            if (prev_dir / f"{f}_importance.csv").is_file():
                shutil.copy2(prev_dir / f"{f}_importance.csv", model_dir / f"{f}_importance.csv")
            if f in old.get("feature_names", {}):
                new["feature_names"][f] = old["feature_names"][f]
            if f in old.get("best_iteration", {}):
                new.setdefault("best_iteration", {})[f] = old["best_iteration"][f]
        new.setdefault("routes", {}).pop(m, None)
        if m in old.get("routes", {}):
            new["routes"][m] = old["routes"][m]
        for key in ("thresholds", "val_reports", "feature_names", "best_iteration"):
            if m in old.get(key, {}):
                new.setdefault(key, {})[m] = old[key][m]
        # v5: ngưỡng theo vùng đi cùng mô hình -> lấy của bản được phục vụ (bản cũ có thể không có)
        new.get("region_thresholds", {}).pop(m, None)
        if m in old.get("region_thresholds", {}):
            new.setdefault("region_thresholds", {})[m] = old["region_thresholds"][m]
        cal_new[m] = cal_old[m]
    new["release_selection"] = decisions
    joblib.dump(cal_new, model_dir / "calibrators.joblib")
    from vnfire.models.forecaster import export_calibrators

    export_calibrators(cal_new, model_dir)
    (model_dir / "meta.json").write_text(json.dumps(new, indent=2, default=str), encoding="utf-8")
    return decisions


if __name__ == "__main__":
    print(json.dumps(select_against_prev(), indent=2))
