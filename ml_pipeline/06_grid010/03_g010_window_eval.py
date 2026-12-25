"""Grid 0.1° — re-score the first training with the OLD 0.25° label definition (cumulative window).

Old 0.25° targets (verified on weather_forecast_grid_features_v4.parquet, 100% match):
    target_fire_24h = fire on day t0+1
    target_fire_48h = fire on ANY day of t0+1..t0+2
    target_fire_72h = fire on ANY day of t0+1..t0+3
At 0.1° the window label is rebuilt from vnfire's single-day labels: y_win_k = max(y_lead1..y_leadk).

No retraining: per-lead scores already cached by 01_g010_train_folds_modal.py are joined on (issue day t0, cell), and a
small logistic combiner on logit(score_lead1..k) is fit on the TUNE year only (window label), then applied to the
pseudo-test year. Noisy-OR (per-lead Platt on tune) is reported as a robustness check.

Variants: B0 (v5.0 recipe), S0, S1 (0.25° stacker), H = hybrid recommended after v1 (S0 for lead 1, B0 for leads 2–3).
KPI as 02_g010_evaluate.py: TP at the FP budget of B0 (window) at its tune-year F1 threshold; paired day bootstrap
pooled over 2023 + 2024. Rows = (t0, cell) that have a valid label on all three target days (same rows for 24/48/72h).
Also recomputes the old 0.25° M1_v5 Test metrics per horizon from the exported predictions for the side-by-side table.

Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/03_g010_window_eval.py
"""

from __future__ import annotations

import importlib.util
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("g010_eval", Path(__file__).with_name("02_g010_evaluate.py"))
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)  # type: ignore[union-attr]

from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import NORTH, REGION_NAMES, region_codes_of  # noqa: E402

OUT_JSON = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v1_window_eval.json"
OUT_MD = ROOT / "reports" / "GRID010_V1_WINDOW_24_48_72_REPORT.md"
OLD_PREDS = ROOT / "data" / "05_multimodal_fusion" / "analysis" / "v56_preds_val_test.parquet"
OLD_META = ROOT / "data" / "05_multimodal_fusion" / "analysis" / "v56_preds_meta.json"
WINDOWS = {"24h": 1, "48h": 2, "72h": 3}
KINDS = ("B0", "S0", "S1")
VARIANTS = {"B0": ("B0", "B0", "B0"), "S0": ("S0", "S0", "S0"), "S1": ("S1", "S1", "S1"), "H": ("S0", "B0", "B0")}
COMPARISONS = [("H", "B0", "Lai H (S0 lead 1 + v5.0 lead 2–3) so với v5.0"),
               ("S0", "B0", "S0 (cả 3 lead) so với v5.0"),
               ("S1", "B0", "S1 so với v5.0")]
KM2_010, KM2_025 = 123.0, 770.0


@lru_cache(maxsize=None)
def load(name: str) -> dict[str, Any]:
    r = E.load(name)
    assert r is not None, f"missing run {name}"
    return r


def lead_scores(kind: str, fold: str, part: str, lead: int) -> pd.DataFrame:
    if kind == "B0":
        d = load(f"B0_{fold}_tuned")["parts"][f"{part}_L{lead}"]
        s = d["p"].astype(np.float64)
    else:
        r = load(f"{kind}_{fold}_L{lead}_tuned")
        d = r["parts"][f"{part}_L{lead}"]
        s = expit(r["platt"][0] * d["z"].astype(np.float64) + r["platt"][1])
    return pd.DataFrame({"t0": d["T"].astype(np.int64) - lead, "cell": d["cell"].astype(np.int64),
                         f"y{lead}": d["y"].astype(np.int8), f"{kind}{lead}": s})


def frame(fold: str, part: str) -> pd.DataFrame:
    """(t0, cell) rows with labels y1..y3 and every kind's per-lead score (inner join: all 3 target days valid)."""
    df = None
    for lead in (1, 2, 3):
        f = None
        for kind in KINDS:
            x = lead_scores(kind, fold, part, lead)
            if f is None:
                f = x
            else:
                f = f.merge(x, on=["t0", "cell"], how="inner", suffixes=("", "_dup"))
                assert (f[f"y{lead}"] == f[f"y{lead}_dup"]).all(), "label mismatch between variants"
                f = f.drop(columns=[f"y{lead}_dup"])
        df = f if df is None else df.merge(f, on=["t0", "cell"], how="inner")
    return df.sort_values(["t0", "cell"]).reset_index(drop=True)


def lg(s: np.ndarray) -> np.ndarray:
    return logit(np.clip(s, 1e-7, 1 - 1e-7))


def window_scores(tune: pd.DataFrame, ev: pd.DataFrame, var: str, k: int) -> dict[str, np.ndarray]:
    srcs = VARIANTS[var][:k]
    cols = [f"{src}{j + 1}" for j, src in enumerate(srcs)]
    yt = tune[[f"y{j}" for j in range(1, k + 1)]].max(axis=1).to_numpy()
    Xt, Xe = lg(tune[cols].to_numpy()), lg(ev[cols].to_numpy())
    lr = LogisticRegression(C=10.0, max_iter=2000).fit(Xt, yt)
    # noisy-OR on per-lead Platt (each lead calibrated to its own single-day label on tune)
    qe, qt = np.ones(len(ev)), np.ones(len(tune))
    for j, c in enumerate(cols, start=1):
        pl = LogisticRegression(C=10.0, max_iter=1000).fit(lg(tune[[c]].to_numpy()), tune[f"y{j}"].to_numpy())
        qe *= 1 - pl.predict_proba(lg(ev[[c]].to_numpy()))[:, 1]
        qt *= 1 - pl.predict_proba(lg(tune[[c]].to_numpy()))[:, 1]
    return {"lr_eval": lr.predict_proba(Xe)[:, 1], "lr_tune": lr.predict_proba(Xt)[:, 1],
            "nor_eval": 1 - qe, "nor_tune": 1 - qt, "coef": np.r_[lr.coef_.ravel(), lr.intercept_]}


def f1_alerts(st: np.ndarray, yt: np.ndarray, se: np.ndarray) -> np.ndarray:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(st, yt)
    return iso.predict(se) >= best_f1_threshold(yt, iso.predict(st))


def old_025() -> dict[str, Any]:
    d = pd.read_parquet(OLD_PREDS)
    m = json.loads(OLD_META.read_text(encoding="utf-8"))
    t = d[(d["split"] == "test") & (d["is_forest_eligible"] == 1)]
    nd = t["issue_date"].nunique()
    out: dict[str, Any] = {"cells": int(t["grid_id"].nunique()), "days": int(nd)}
    for h in WINDOWS:
        y, p = t[f"gt_forecast_risk_{h}"].to_numpy(), t[f"p_m1_{h}"].to_numpy()
        a = p >= m["horizons"][h]["m1"]["th_watch_valF1"]
        new = t["is_fresh_regime"].to_numpy() == 1
        pr = float(average_precision_score(y, p))
        out[h] = {"base": round(float(y.mean()), 4), "pr_auc": round(pr, 4), "lift": round(pr / y.mean(), 1),
                  "pr_new": round(float(average_precision_score(y[new], p[new])), 4),
                  "alerts_per_day": round(float(a.sum() / nd), 1), "km2_per_day": round(float(a.sum() / nd * KM2_025)),
                  "precision": round(float((a & (y == 1)).sum() / a.sum()), 3), "recall": round(float((a & (y == 1)).sum() / y.sum()), 3)}
    return out


def main() -> None:
    t_start = time.time()
    grid = load_grid()
    region = region_codes_of(grid).astype(np.int64)
    north = np.isin(region, [REGION_NAMES.index(r) for r in NORTH])
    ff3 = np.load(E.FEAT / "ff_3d.npy", mmap_mode="r")
    res: dict[str, Any] = {"old_025": old_025(), "windows": {}}
    print(f"[old 0.25] {res['old_025']}", flush=True)

    frames = {f: (frame(f, "tune"), frame(f, "eval")) for f in E.FOLDS}
    for f, (tu, ev) in frames.items():
        print(f"[fold {f}] tune rows {len(tu):,} eval rows {len(ev):,} eval days {ev['t0'].nunique()}", flush=True)

    for h, k in WINDOWS.items():
        W: dict[str, Any] = {"folds": {}}
        pooled: dict[str, list] = {"y": [], "t0": [], **{v: [] for v in VARIANTS}}
        budget_total = 0.0
        for fold in E.FOLDS:
            tu, ev = frames[fold]
            yt = tu[[f"y{j}" for j in range(1, k + 1)]].max(axis=1).to_numpy()
            y = ev[[f"y{j}" for j in range(1, k + 1)]].max(axis=1).to_numpy()
            t0, cell = ev["t0"].to_numpy(), ev["cell"].to_numpy()
            new = np.asarray(ff3[t0, cell]) == 0
            nb = north[cell]
            n_days = len(np.unique(t0))
            sc = {v: window_scores(tu, ev, v, k) for v in VARIANTS}
            a_b0 = f1_alerts(sc["B0"]["lr_tune"], yt, sc["B0"]["lr_eval"])
            budget = float((a_b0 & (y == 0)).sum())
            budget_total += budget
            F: dict[str, Any] = {"n_days": n_days, "rows": int(len(y)), "base": round(float(y.mean()), 4),
                                 "positives": int(y.sum()), "fp_budget": int(budget), "variants": {}}
            for v, s in sc.items():
                pr = float(average_precision_score(y, s["lr_eval"]))
                a = f1_alerts(s["lr_tune"], yt, s["lr_eval"])
                tp, _ = E.tp_at_fp(y, s["lr_eval"], budget)
                F["variants"][v] = {
                    "pr_auc": round(pr, 5), "lift": round(pr / y.mean(), 1),
                    "pr_auc_noisy_or": round(float(average_precision_score(y, s["nor_eval"])), 5),
                    "pr_auc_new": round(float(average_precision_score(y[new], s["lr_eval"][new])), 5),
                    "pr_auc_north": round(float(average_precision_score(y[nb], s["lr_eval"][nb])), 5),
                    "tp_at_budget": tp, "combiner_coef": [round(float(c), 3) for c in s["coef"]],
                    "op": {"alerts_per_day": round(float(a.sum() / n_days), 1), "km2_per_day": round(float(a.sum() / n_days * KM2_010)),
                           "precision": round(float((a & (y == 1)).sum() / max(a.sum(), 1)), 3),
                           "recall": round(float((a & (y == 1)).sum() / max(y.sum(), 1)), 3),
                           "recall_new": round(float((a & (y == 1) & new).sum() / max(((y == 1) & new).sum(), 1)), 3)}}
                pooled[v].append(s["lr_eval"])
            pooled["y"].append(y)
            pooled["t0"].append(t0)
            W["folds"][fold] = F
            print(f"[{h} fold {fold}] base {F['base']:.4f} budget {int(budget):,} | " +
                  " | ".join(f"{v} PR {x['pr_auc']:.4f} (nOR {x['pr_auc_noisy_or']:.4f}) TP {x['tp_at_budget']:,}"
                             for v, x in F["variants"].items()), flush=True)
        y, t0 = np.concatenate(pooled["y"]), np.concatenate(pooled["t0"])
        # t0 day indices of the two folds never overlap (different years), so pooling by t0 is a pooled day bootstrap
        n_days = len(np.unique(t0))
        fpd = budget_total / n_days
        W["pooled"] = {"n_days": n_days, "fp_per_day": round(fpd, 2), "comparisons": []}
        for b, a, label in COMPARISONS:
            bs = E.fast_boot(t0, y, np.concatenate(pooled[a]), np.concatenate(pooled[b]), fpd)
            W["pooled"]["comparisons"].append({"b": b, "a": a, "label": label, **bs})
            print(f"  [{h}] {b} vs {a} ΔTP {bs['d_tp']['mean']:+.0f} [{bs['d_tp']['lo']:+.0f},{bs['d_tp']['hi']:+.0f}] "
                  f"ΔPR {bs['d_pr']['mean']:+.4f} [{bs['d_pr']['lo']:+.4f},{bs['d_pr']['hi']:+.4f}]", flush=True)
        res["windows"][h] = W
    res["elapsed_s"] = round(time.time() - t_start, 1)
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(res)
    print(f"[window] DONE -> {OUT_JSON}, {OUT_MD} ({res['elapsed_s']}s)", flush=True)


def write_report(r: dict[str, Any]) -> None:
    o = r["old_025"]
    L = ["# LƯỚI 0,1° — CHẤM LẠI LẦN TRAIN ĐẦU THEO ĐỊNH NGHĨA 24h/48h/72h CŨ (CỬA SỔ CỘNG DỒN)", "",
         "- **Định nghĩa cũ (0,25°), đã kiểm tra trên dữ liệu (khớp 100%):** 24h = cháy ngày t0+1; 48h = cháy **bất kỳ ngày nào** "
         "t0+1..t0+2; 72h = cháy bất kỳ ngày nào t0+1..t0+3.",
         "- **Ở 0,1°:** nhãn cửa sổ = cháy ở lead 1 **hoặc** … lead k (nhãn từng ngày của vnfire). Chỉ giữ (t0, ô) có nhãn hợp lệ "
         "cả 3 ngày, nên cùng một tập dòng cho 24/48/72h.",
         "- **Không train lại.** Dự báo từng lead đã có; mỗi mô hình được gộp thành xác suất cửa sổ bằng hồi quy logistic trên "
         "logit(điểm lead 1..k), **fit trên năm tinh chỉnh** rồi áp lên năm test giả. Noisy-OR chỉ để kiểm tra chéo.",
         "- **Mô hình:** B0 = v5.0; S0, S1 = bộ trộn 0,25°; **H = lai** (S0 cho lead 1, B0 cho lead 2–3; đề xuất tạm sau lần 1).",
         "- **KPI:** TP ở ngân sách FP của B0 (ngưỡng F1 chọn trên năm tinh chỉnh), bootstrap ghép cặp theo ngày, gộp 2023 + 2024.", ""]
    for h, W in r["windows"].items():
        L += [f"## {h}", ""]
        for fold, F in W["folds"].items():
            L += [f"**Fold {fold} (test giả {E.EVAL_YEAR[fold]})**: {F['rows']:,} ô-ngày, tỉ lệ cháy {F['base']:.2%}, "
                  f"ngân sách `{F['fp_budget']:,}` FP.", "",
                  "| Mô hình | PR-AUC | Lift | PR (noisy-OR) | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới |",
                  "|---|---|---|---|---|---|---|---|"]
            for v, x in F["variants"].items():
                q = x["op"]
                L.append(f"| `{v}` | {x['pr_auc']:.4f} | {x['lift']}× | {x['pr_auc_noisy_or']:.4f} | {x['pr_auc_new']:.4f} | "
                         f"{x['pr_auc_north']:.4f} | **{x['tp_at_budget']:,}** | {q['alerts_per_day']} · {q['km2_per_day']:,} · "
                         f"{q['precision']} · {q['recall']} · {q['recall_new']} |")
            L.append("")
        P = W["pooled"]
        L += [f"**Gộp 2023 + 2024** ({P['n_days']} ngày, ngân sách {P['fp_per_day']} FP/ngày):", "",
              "| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |", "|---|---|---|"]
        for c in P["comparisons"]:
            ok = "✅" if c["d_tp"]["lo"] > 0 else ("❌" if c["d_tp"]["hi"] < 0 else "≈")
            L.append(f"| {c['label']} | {c['d_tp']['mean']:+.0f} [{c['d_tp']['lo']:+.0f}, {c['d_tp']['hi']:+.0f}] {ok} | "
                     f"{c['d_pr']['mean']:+.4f} [{c['d_pr']['lo']:+.4f}, {c['d_pr']['hi']:+.4f}] |")
        L.append("")
    L += ["## So với 0,25° cũ theo cùng định nghĩa", "",
          f"0,25° = M1_v5 trên Test thật (2025-07 → 2026-11, {o['cells']} ô rừng, {o['days']} ngày, ngưỡng watch = F1 trên val). "
          "0,1° = mô hình lai H, test giả 2023 / 2024.", "",
          "| Mốc | Mô hình | Tỉ lệ cháy | PR-AUC | Lift | PR cháy mới | Cảnh báo/ngày | km²/ngày | Precision | Recall |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for h in WINDOWS:
        x = o[h]
        L.append(f"| {h} | 0,25° M1_v5 | {x['base']:.2%} | {x['pr_auc']:.3f} | {x['lift']}× | {x['pr_new']:.3f} | {x['alerts_per_day']} | "
                 f"{x['km2_per_day']:,} | {x['precision']} | {x['recall']} |")
        fs = r["windows"][h]["folds"]
        H = [fs[f]["variants"]["H"] for f in E.FOLDS]
        L.append(f"| {h} | 0,1° H | " + " / ".join(f"{fs[f]['base']:.2%}" for f in E.FOLDS) + " | " +
                 " / ".join(f"{v['pr_auc']:.3f}" for v in H) + " | " + " / ".join(f"{v['lift']}×" for v in H) + " | " +
                 " / ".join(f"{v['pr_auc_new']:.3f}" for v in H) + " | " + " / ".join(f"{v['op']['alerts_per_day']}" for v in H) + " | " +
                 " / ".join(f"{v['op']['km2_per_day']:,}" for v in H) + " | " + " / ".join(f"{v['op']['precision']}" for v in H) + " | " +
                 " / ".join(f"{v['op']['recall']}" for v in H) + " |")
    L += ["", "Lưu ý: vẫn khác giai đoạn chấm (Test thật so với test giả), khác nguồn nhãn (FIRMS mọi VIIRS so với VIIRS vệ tinh chính "
          "trên điểm ảnh rừng) và khác kích thước ô. \"Cháy mới\": 0,25° = `is_fresh_regime`, 0,1° = `ff_3d` tại t0 bằng 0.", ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
