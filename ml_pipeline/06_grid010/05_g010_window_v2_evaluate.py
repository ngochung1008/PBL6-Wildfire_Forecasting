"""Grid 0.1° — evaluate v2 (models trained directly on the 24h/48h/72h window labels, 04_g010_window_train_modal.py)
against v1 (per-day models combined into windows, 03_g010_window_eval.py) and the old 0.25° M1_v5.

Rows: (issue day t0, cell) present in EVERY compared model (inner join) on the pseudo-test years 2023 (fold A) and
2024 (fold B). KPI: TP at the FP budget of WB0 (direct-window v5.0 recipe) at its tune-year F1 threshold; paired
day bootstrap pooled over both years. Thresholds / isotonic of every model come from its own tune year.

Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/05_g010_window_v2_evaluate.py
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _mod(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


E = _mod("g010_eval", "02_g010_evaluate.py")
W1 = _mod("g010_win1", "03_g010_window_eval.py")

from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import NORTH, REGION_NAMES, region_codes_of  # noqa: E402

RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_win"
OUT_JSON = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v2_window_eval.json"
OUT_MD = ROOT / "reports" / "GRID010_V2_WINDOW_TRAIN_REPORT.md"
WINDOWS = {"24h": 1, "48h": 2, "72h": 3}
MODELS = ("H1", "WB0", "WBC", "WBN", "WBNn", "WBNx", "WSN")
DESC = {"H1": "v1: ghép từng ngày (S0 lead 1 + v5.0 lead 2–3)", "WB0": "v5.0 train thẳng theo cửa sổ (không NWP)",
        "WBC": "WB0 + khí hậu cháy của cả cửa sổ (W_clim_ff), không NWP", "WBN": "WBC + dự báo thời tiết NWP từng ngày",
        "WBNn": "WBN + gấp 3 mẫu âm (15%)", "WBNx": "WBN + gấp 6 mẫu âm (30%)", "WSN": "bộ trộn 0,25° + NWP (mẫu âm 5,1%)"}
COMPARISONS = [
    ("WB0", "H1", "Train thẳng theo cửa sổ so với ghép từng ngày (cùng đặc trưng, không NWP)"),
    ("WBC", "WB0", "Thêm khí hậu cháy của cả cửa sổ"),
    ("WBN", "WBC", "Thêm dự báo thời tiết NWP (riêng phần NWP)"),
    ("WBNn", "WBN", "Gấp 3 mẫu âm"),
    ("WBNx", "WBNn", "Gấp 6 so với gấp 3 mẫu âm"),
    ("WSN", "WBNn", "Bộ trộn 0,25° + NWP so với LightGBM + NWP + gấp 3 mẫu âm"),
    ("WBNn", "H1", "TỔNG: WBNn so với v1 (bản đã báo trước)"),
    ("WBNx", "H1", "TỔNG: WBNx so với v1"),
    ("WBNx", "WB0", "TỔNG: WBNx so với v5.0 train thẳng"),
]


def load(name: str) -> dict[str, Any]:
    return pickle.loads((RUNS / f"{name}.pkl").read_bytes())


def keyed(t0: np.ndarray, cell: np.ndarray) -> np.ndarray:
    return t0.astype(np.int64) * 4096 + cell.astype(np.int64)


def main() -> None:
    t_start = time.time()
    grid = load_grid()
    region = region_codes_of(grid).astype(np.int64)
    north = np.isin(region, [REGION_NAMES.index(r) for r in NORTH])
    ff3 = np.load(E.FEAT / "ff_3d.npy", mmap_mode="r")
    res: dict[str, Any] = {"old_025": W1.old_025(), "windows": {}, "runs": {}}
    v1_frames = {f: (W1.frame(f, "tune"), W1.frame(f, "eval")) for f in E.FOLDS}

    for h, k in WINDOWS.items():
        Wd: dict[str, Any] = {"folds": {}}
        pooled: dict[str, list] = {"y": [], "t0": [], **{m: [] for m in MODELS}}
        budget_total = 0.0
        for fold in E.FOLDS:
            sc: dict[str, dict[str, Any]] = {}
            # v1 hybrid, combined per window with the tune-year logistic combiner
            tu, ev = v1_frames[fold]
            ws = W1.window_scores(tu, ev, "H", k)
            yt1 = tu[[f"y{j}" for j in range(1, k + 1)]].max(axis=1).to_numpy()
            sc["H1"] = {"tune": (ws["lr_tune"], yt1), "eval_key": keyed(ev["t0"].to_numpy(), ev["cell"].to_numpy()),
                        "eval_p": ws["lr_eval"], "eval_y": ev[[f"y{j}" for j in range(1, k + 1)]].max(axis=1).to_numpy()}
            for m in MODELS[1:]:
                r = load(f"{m}_{fold}_{h}")
                res["runs"][f"{m}_{fold}_{h}"] = {kk: r.get(kk) for kk in ("rounds", "coefs", "alpha", "tune_pr_auc", "comp_tune_pr",
                                                                          "eval_pr_auc", "elapsed_s")} | {"top_features": r["top_features"][:12]}
                pt, pe = r["parts"]["tune"], r["parts"]["eval"]
                sc[m] = {"tune": (pt["p"].astype(np.float64), pt["y"]), "eval_key": keyed(pe["t0"], pe["cell"]),
                         "eval_p": pe["p"].astype(np.float64), "eval_y": pe["y"]}
            common = sc["WB0"]["eval_key"]
            for m in MODELS:
                common = np.intersect1d(common, sc[m]["eval_key"])
            al: dict[str, np.ndarray] = {}
            y = None
            for m in MODELS:
                idx = np.searchsorted(sc[m]["eval_key"], common) if np.all(np.diff(sc[m]["eval_key"]) > 0) else None
                if idx is None:
                    o = np.argsort(sc[m]["eval_key"])
                    idx = o[np.searchsorted(sc[m]["eval_key"][o], common)]
                assert np.array_equal(sc[m]["eval_key"][idx], common)
                al[m] = sc[m]["eval_p"][idx]
                ym = np.asarray(sc[m]["eval_y"])[idx].astype(np.int8)
                if y is None:
                    y = ym
                assert np.array_equal(y, ym), f"label mismatch {m}"
            t0, cell = (common // 4096).astype(np.int64), (common % 4096).astype(np.int64)
            new = np.asarray(ff3[t0, cell]) == 0
            nb = north[cell]
            n_days = len(np.unique(t0))
            st, yt = sc["WB0"]["tune"]
            a_b0 = W1.f1_alerts(st, yt, al["WB0"])
            budget = float((a_b0 & (y == 0)).sum())
            budget_total += budget
            F: dict[str, Any] = {"rows": int(len(y)), "n_days": n_days, "base": round(float(y.mean()), 4), "fp_budget": int(budget), "models": {}}
            for m in MODELS:
                s = al[m]
                st, yt = sc[m]["tune"]
                a = W1.f1_alerts(st, yt, s)
                pr = float(average_precision_score(y, s))
                tp, _ = E.tp_at_fp(y, s, budget)
                F["models"][m] = {
                    "pr_auc": round(pr, 5), "lift": round(pr / y.mean(), 1),
                    "pr_auc_new": round(float(average_precision_score(y[new], s[new])), 5),
                    "pr_auc_north": round(float(average_precision_score(y[nb], s[nb])), 5),
                    "tp_at_budget": tp,
                    "op": {"alerts_per_day": round(float(a.sum() / n_days), 1), "km2_per_day": round(float(a.sum() / n_days * W1.KM2_010)),
                           "precision": round(float((a & (y == 1)).sum() / max(a.sum(), 1)), 3),
                           "recall": round(float((a & (y == 1)).sum() / max(y.sum(), 1)), 3),
                           "recall_new": round(float((a & (y == 1) & new).sum() / max(((y == 1) & new).sum(), 1)), 3),
                           "recall_north": round(float((a & (y == 1) & nb).sum() / max(((y == 1) & nb).sum(), 1)), 3)}}
                pooled[m].append(s)
            pooled["y"].append(y)
            pooled["t0"].append(t0)
            Wd["folds"][fold] = F
            print(f"[{h} fold {fold}] rows {len(y):,} base {F['base']:.4f} budget {int(budget):,} | " +
                  " | ".join(f"{m} PR {x['pr_auc']:.4f} TP {x['tp_at_budget']:,}" for m, x in F["models"].items()), flush=True)
        y, t0 = np.concatenate(pooled["y"]), np.concatenate(pooled["t0"])
        n_days = len(np.unique(t0))
        fpd = budget_total / n_days
        Wd["pooled"] = {"n_days": n_days, "fp_per_day": round(fpd, 2), "comparisons": []}
        for b, a, label in COMPARISONS:
            bs = E.fast_boot(t0, y, np.concatenate(pooled[a]), np.concatenate(pooled[b]), fpd)
            Wd["pooled"]["comparisons"].append({"b": b, "a": a, "label": label, **bs})
            print(f"  [{h}] {b} vs {a} ΔTP {bs['d_tp']['mean']:+.0f} [{bs['d_tp']['lo']:+.0f},{bs['d_tp']['hi']:+.0f}] "
                  f"ΔPR {bs['d_pr']['mean']:+.4f} [{bs['d_pr']['lo']:+.4f},{bs['d_pr']['hi']:+.4f}]", flush=True)
        res["windows"][h] = Wd
    res["elapsed_s"] = round(time.time() - t_start, 1)
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    write_report(res)
    print(f"[v2] DONE -> {OUT_JSON}, {OUT_MD} ({res['elapsed_s']}s)", flush=True)


def write_report(r: dict[str, Any]) -> None:
    o = r["old_025"]
    L = ["# LƯỚI 0,1° — v2: TRAIN THẲNG THEO NHÃN 24h/48h/72h (NHƯ 0,25°) + NWP + BỘ TRỘN", "",
         "- **Nhãn** (giống 0,25°): 24h = cháy ngày t0+1; 48h = cháy bất kỳ ngày nào t0+1..t0+2; 72h = t0+1..t0+3. "
         "Chỉ dùng (t0, ô) có nhãn hợp lệ cả k ngày. **Mỗi khung một mô hình riêng.**",
         "- **Fold:** A = train 2012-03→2021, tinh chỉnh 2022, test giả 2023 · B = train →2022, tinh chỉnh 2023, test giả 2024. "
         "Một cửa sổ chỉ thuộc một giai đoạn khi cả k ngày nằm trong đó. Test thật (2025→) không dùng.",
         "- **NWP:** thời tiết dự báo cho từng ngày trong cửa sổ = ERA5-Land + sai số lấy từ dự báo Open-Meteo thật năm 2024 "
         "(16 ô; sai số t_max lead 1 ≈ 2,2°C). Mô phỏng giống nhau cho train / tinh chỉnh / test giả.",
         "- **KPI:** TP ở ngân sách FP của WB0 (ngưỡng F1 trên năm tinh chỉnh), bootstrap ghép cặp theo ngày gộp 2023 + 2024, "
         "trên tập (t0, ô) chung của mọi mô hình.", "", "| Mã | Mô hình |", "|---|---|"]
    L += [f"| `{m}` | {DESC[m]} |" for m in MODELS]
    L.append("")
    for h, Wd in r["windows"].items():
        L += [f"## {h}", ""]
        for fold, F in Wd["folds"].items():
            L += [f"**Fold {fold} (test giả {E.EVAL_YEAR[fold]})**: {F['rows']:,} ô-ngày, tỉ lệ cháy {F['base']:.2%}, ngân sách `{F['fp_budget']:,}` FP.", "",
                  "| Mô hình | PR-AUC | Lift | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới · recall Bắc |",
                  "|---|---|---|---|---|---|---|"]
            for m, x in F["models"].items():
                q = x["op"]
                L.append(f"| `{m}` | {x['pr_auc']:.4f} | {x['lift']}× | {x['pr_auc_new']:.4f} | {x['pr_auc_north']:.4f} | **{x['tp_at_budget']:,}** | "
                         f"{q['alerts_per_day']} · {q['km2_per_day']:,} · {q['precision']} · {q['recall']} · {q['recall_new']} · {q['recall_north']} |")
            L.append("")
        P = Wd["pooled"]
        L += [f"**Gộp 2023 + 2024** ({P['n_days']} ngày, ngân sách {P['fp_per_day']} FP/ngày):", "",
              "| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |", "|---|---|---|"]
        for c in P["comparisons"]:
            ok = "✅" if c["d_tp"]["lo"] > 0 else ("❌" if c["d_tp"]["hi"] < 0 else "≈")
            L.append(f"| {c['label']} (`{c['b']}` − `{c['a']}`) | {c['d_tp']['mean']:+.0f} [{c['d_tp']['lo']:+.0f}, {c['d_tp']['hi']:+.0f}] {ok} | "
                     f"{c['d_pr']['mean']:+.4f} [{c['d_pr']['lo']:+.4f}, {c['d_pr']['hi']:+.4f}] |")
        L.append("")
    L += ["## Ma trận chấp nhận (CI ΔTP > 0 ở cả 3 khung)", "", "| So sánh | 24h | 48h | 72h | Kết luận |", "|---|---|---|---|---|"]
    for b, a, label in COMPARISONS:
        cells, ok = [], 0
        for h in WINDOWS:
            c = next(c for c in r["windows"][h]["pooled"]["comparisons"] if c["b"] == b and c["a"] == a)
            good = c["d_tp"]["lo"] > 0
            ok += good
            cells.append(f"{c['d_tp']['mean']:+.0f} {'✅' if good else ('❌' if c['d_tp']['hi'] < 0 else '≈')}")
        L.append(f"| {label} | " + " | ".join(cells) + f" | {'**ĐẠT**' if ok == 3 else f'{ok}/3'} |")
    L += ["", "## So với 0,25° cũ (cùng định nghĩa nhãn)", "",
          f"0,25° = M1_v5 (có NWP) trên Test thật 2025-07 → 2026-11, {o['cells']} ô rừng. 0,1° = test giả 2023 / 2024.", "",
          "| Khung | Mô hình | Tỉ lệ cháy | PR-AUC | Lift | PR cháy mới | Cảnh báo/ngày | km²/ngày | Precision | Recall |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for h in WINDOWS:
        x = o[h]
        L.append(f"| {h} | 0,25° M1_v5 | {x['base']:.2%} | {x['pr_auc']:.3f} | {x['lift']}× | {x['pr_new']:.3f} | {x['alerts_per_day']} | "
                 f"{x['km2_per_day']:,} | {x['precision']} | {x['recall']} |")
        fs = r["windows"][h]["folds"]
        for m in ("H1", "WBNn", "WBNx"):
            v = [fs[f]["models"][m] for f in E.FOLDS]
            j = lambda f: " / ".join(f(z) for z in v)  # noqa: E731
            L.append(f"| {h} | 0,1° {m} | " + " / ".join(f"{fs[f]['base']:.2%}" for f in E.FOLDS) + f" | {j(lambda z: format(z['pr_auc'], '.3f'))} | "
                     f"{j(lambda z: str(z['lift']) + '×')} | {j(lambda z: format(z['pr_auc_new'], '.3f'))} | {j(lambda z: str(z['op']['alerts_per_day']))} | "
                     f"{j(lambda z: format(z['op']['km2_per_day'], ','))} | {j(lambda z: str(z['op']['precision']))} | {j(lambda z: str(z['op']['recall']))} |")
    L += ["", "## Thông số các job", "", "| Job | Số vòng | Hệ số trộn | PR tinh chỉnh | PR test giả | Thời gian (s) | Top 5 đặc trưng (gain) |", "|---|---|---|---|---|---|---|"]
    for kname, m in r["runs"].items():
        co = ", ".join(f"{c:.2f}" for c in m["coefs"]) if m.get("coefs") else "—"
        top = ", ".join(f"{n} {g:.2f}" for n, g in m["top_features"][:5])
        L.append(f"| `{kname}` | {m.get('rounds')} | {co} | {m.get('tune_pr_auc') or '—'} | {m.get('eval_pr_auc')} | {m.get('elapsed_s')} | {top} |")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
