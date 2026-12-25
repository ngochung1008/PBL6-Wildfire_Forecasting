"""Grid 0.1° — evaluate the first training (01_g010_train_folds_modal.py) on the pseudo-test years 2023 + 2024.

KPI (as Stage 05 v6): TP at a fixed FP budget = FP that the v5.0 recipe (B0, tuned) makes on the pseudo-test year at
its own tune-year F1 threshold. Paired day-block bootstrap POOLED over both pseudo-test years (2023 + 2024).
Acceptance of a change = CI of ΔTP > 0 at every lead (1, 2, 3).
Also: PR-AUC (all / new fires / by region), operating point (F1 threshold chosen on the tune year), B0 reproduction.

Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/02_g010_evaluate.py
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import NORTH, REGION_NAMES, region_codes_of  # noqa: E402

RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs"
OUT_JSON = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v1_eval.json"
OUT_MD = ROOT / "reports" / "GRID010_V1_FIRST_TRAIN_REPORT.md"
FEAT = ROOT / "data" / "v4" / "cube" / "feat"
LEADS = (1, 2, 3)
FOLDS = ("A", "B")
EVAL_YEAR = {"A": 2023, "B": 2024}
N_BOOT = 400
V5_REPRO_REF = 0.2321  # reports/v5/EXPERIMENTS.md, E5_v5_regw val PR-AUC (lead 1, isotonic on val 2024)
VARIANTS = ("B0_tuned", "S0_tuned", "S1_tuned", "B0_refit", "S0_refit", "S1_refit")
COMPARISONS = [  # (B, A): ΔTP = B − A
    ("S0_tuned", "B0_tuned", "Kiến trúc 0,25° (S0) so với công thức v5.0"),
    ("S1_tuned", "B0_tuned", "Kiến trúc 0,25° + nền khí hậu (S1) so với v5.0"),
    ("S1_tuned", "S0_tuned", "Nền khí hậu: S1 so với S0"),
    ("B0_refit", "B0_tuned", "Refit ×2 (E1) cho công thức v5.0"),
    ("S0_refit", "S0_tuned", "Refit ×2 (E1) cho S0"),
    ("S1_refit", "S1_tuned", "Refit ×2 (E1) cho S1"),
    ("S0_refit", "B0_refit", "S0 so với v5.0, cả hai đều refit"),
    ("S1_refit", "B0_refit", "S1 so với v5.0, cả hai đều refit"),
    ("S0_refit", "B0_tuned", "TỔNG: S0 refit so với công thức v5.0 hiện tại"),
    ("S1_refit", "B0_tuned", "TỔNG: S1 refit so với công thức v5.0 hiện tại"),
]


def load(name: str) -> dict[str, Any] | None:
    p = RUNS / f"{name}.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


def scores(fold: str, lead: int) -> dict[str, Any]:
    """Eval-year scores of every variant (ranking scale) + tune-year scores of the tuned ones (for thresholds)."""
    out: dict[str, Any] = {"eval": {}, "tune": {}}
    ref = None
    for v in VARIANTS:
        kind, mode = v.split("_")
        name = f"B0_{fold}_{mode}" if kind == "B0" else f"{kind}_{fold}_L{lead}_{mode}"
        r = load(name)
        if r is None:
            continue
        for part in ("eval", "tune"):
            d = r["parts"].get(f"{part}_L{lead}")
            if d is None:
                continue
            s = d["p"].astype(np.float64) if kind == "B0" else expit(r["platt"][0] * d["z"].astype(np.float64) + r["platt"][1])
            if part == "eval":
                if ref is None:
                    ref = d
                    out["y"], out["T"], out["cell"] = d["y"].astype(np.int8), d["T"], d["cell"].astype(np.int64)
                else:
                    assert np.array_equal(ref["T"], d["T"]) and np.array_equal(ref["cell"], d["cell"]), f"row mismatch {name}"
            out[part][v] = s
            if part == "tune":
                out.setdefault("tune_y", {})[v] = d["y"].astype(np.int8)
    return out


def fast_boot(days: np.ndarray, y: np.ndarray, pa: np.ndarray, pb: np.ndarray, fp_per_day: float, seed: int = 17) -> dict[str, Any]:
    """Paired day-block bootstrap with day-multiplicity weights on a single pre-sorted ranking (O(n) per replicate)."""
    rng = np.random.default_rng(seed)
    ud, di = np.unique(days, return_inverse=True)
    n_days = len(ud)
    oa, ob = np.argsort(-pa, kind="mergesort"), np.argsort(-pb, kind="mergesort")
    ya, yb, da, db = y[oa].astype(np.float64), y[ob].astype(np.float64), di[oa], di[ob]

    def stats(ys: np.ndarray, dd: np.ndarray, cnt: np.ndarray, budget: float) -> tuple[float, float]:
        w = cnt[dd]
        tp, fp = np.cumsum(ys * w), np.cumsum((1 - ys) * w)
        P = tp[-1]
        ap = float(np.sum(ys * w * tp / np.maximum(tp + fp, 1e-12)) / max(P, 1e-12))
        ix = np.searchsorted(fp, budget, side="right") - 1
        return ap, float(tp[ix]) if ix >= 0 else 0.0

    d_tp, d_pr = [], []
    for _ in range(N_BOOT):
        cnt = np.bincount(rng.integers(0, n_days, size=n_days), minlength=n_days).astype(np.float64)
        b = fp_per_day * n_days
        ap_a, tp_a = stats(ya, da, cnt, b)
        ap_b, tp_b = stats(yb, db, cnt, b)
        d_tp.append(tp_b - tp_a)
        d_pr.append(ap_b - ap_a)

    def ci(v: list[float]) -> dict[str, float]:
        a = np.asarray(v)
        lo, hi = np.quantile(a, [0.025, 0.975])
        return {"mean": round(float(a.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    return {"d_tp": ci(d_tp), "d_pr": ci(d_pr), "n_days": int(n_days)}


def tp_at_fp(y: np.ndarray, s: np.ndarray, budget: float) -> tuple[int, float]:
    o = np.argsort(-s, kind="mergesort")
    ys = y[o].astype(np.int64)
    fp, tp = np.cumsum(1 - ys), np.cumsum(ys)
    ix = np.searchsorted(fp, budget, side="right") - 1
    return (int(tp[ix]), float(s[o[ix]])) if ix >= 0 else (0, 1.0)


def main() -> None:
    t0 = time.time()
    grid = load_grid()
    region = region_codes_of(grid).astype(np.int64)
    north = np.isin(region, [REGION_NAMES.index(r) for r in NORTH])
    ff3 = np.load(FEAT / "ff_3d.npy", mmap_mode="r")
    res: dict[str, Any] = {"leads": {}, "folds": {}}

    # ---- reproduction of v5.0 (E5_v5_regw) ----
    r = load("B0_R_tuned")
    if r is not None:
        d = r["parts"]["tune_L1"]
        pr_raw = float(average_precision_score(d["y"], d["p"]))
        iso = IsotonicRegression(out_of_bounds="clip").fit(d["p"], d["y"])
        pr_iso = float(average_precision_score(d["y"], iso.predict(d["p"])))
        res["repro"] = {"val2024_lead1_pr_raw": round(pr_raw, 5), "val2024_lead1_pr_iso": round(pr_iso, 5),
                        "reference": V5_REPRO_REF, "rounds": r["rounds"]}
        print(f"[repro] B0 on v5.0 windows: val 2024 lead-1 PR-AUC raw {pr_raw:.4f} / isotonic {pr_iso:.4f} (ref {V5_REPRO_REF})", flush=True)

    for lead in LEADS:
        pooled: dict[str, list] = {"y": [], "T": [], "new": [], "north": [], **{v: [] for v in VARIANTS}}
        budget_total = 0.0
        L: dict[str, Any] = {"folds": {}}
        for fold in FOLDS:
            sc = scores(fold, lead)
            if "B0_tuned" not in sc["eval"]:
                continue
            y, T, cell = sc["y"], sc["T"], sc["cell"]
            new = np.asarray(ff3[T - lead, cell]) == 0
            n_days = len(np.unique(T))
            # FP budget = B0 (tuned) at its tune-year F1 threshold (isotonic-calibrated)
            ty = sc["tune_y"]["B0_tuned"]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(sc["tune"]["B0_tuned"], ty)
            th_b0 = best_f1_threshold(ty, iso.predict(sc["tune"]["B0_tuned"]))
            p_b0 = iso.predict(sc["eval"]["B0_tuned"])
            budget = float(((p_b0 >= th_b0) & (y == 0)).sum())
            budget_total += budget
            F: dict[str, Any] = {"n_days": n_days, "positives": int(y.sum()), "fp_budget": int(budget),
                                 "b0_alerts_per_day": round(float((p_b0 >= th_b0).sum() / n_days), 1), "variants": {}}
            for v, s in sc["eval"].items():
                tp, th = tp_at_fp(y, s, budget)
                # operating point: F1 threshold on the tune year of the tuned sibling, applied to this model's eval scores
                sib = v.replace("_refit", "_tuned")
                op = {}
                if sib in sc["tune"]:
                    st, yt = sc["tune"][sib], sc["tune_y"][sib]
                    isv = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(st, yt)
                    thv = best_f1_threshold(yt, isv.predict(st))
                    a = isv.predict(s) >= thv
                    op = {"alerts_per_day": round(float(a.sum() / n_days), 1),
                          "precision": round(float((a & (y == 1)).sum() / max(a.sum(), 1)), 3),
                          "recall": round(float((a & (y == 1)).sum() / max(y.sum(), 1)), 3),
                          "recall_new": round(float((a & (y == 1) & new).sum() / max(((y == 1) & new).sum(), 1)), 3),
                          "recall_north": round(float((a & (y == 1) & north[cell]).sum() / max(((y == 1) & north[cell]).sum(), 1)), 3)}
                F["variants"][v] = {
                    "pr_auc": round(float(average_precision_score(y, s)), 5),
                    "pr_auc_new": round(float(average_precision_score(y[new], s[new])), 5),
                    "pr_auc_north": round(float(average_precision_score(y[north[cell]], s[north[cell]])), 5),
                    "pr_auc_by_region": {REGION_NAMES[k]: round(float(average_precision_score(y[region[cell] == k], s[region[cell] == k])), 4)
                                         if y[region[cell] == k].sum() > 0 else None for k in range(len(REGION_NAMES))},
                    "tp_at_budget": tp, "op": op}
                pooled[v].append(s)
            pooled["y"].append(y)
            pooled["T"].append(T)
            L["folds"][fold] = F
            print(f"[lead {lead} fold {fold}] budget {int(budget):,} FP ({F['b0_alerts_per_day']} alerts/day) | " +
                  " | ".join(f"{v} PR {x['pr_auc']:.4f} TP {x['tp_at_budget']:,}" for v, x in F["variants"].items()), flush=True)
        if not pooled["y"]:
            continue
        y = np.concatenate(pooled["y"])
        T = np.concatenate(pooled["T"])
        n_days = len(np.unique(T))
        fpd = budget_total / n_days
        L["pooled"] = {"n_days": n_days, "fp_per_day": round(fpd, 2), "comparisons": []}
        for b, a, label in COMPARISONS:
            if len(pooled[a]) != len(FOLDS) or len(pooled[b]) != len(FOLDS):
                continue
            pa, pb = np.concatenate(pooled[a]), np.concatenate(pooled[b])
            bs = fast_boot(T, y, pa, pb, fpd)
            L["pooled"]["comparisons"].append({"b": b, "a": a, "label": label, **bs})
            print(f"  [lead {lead}] {b:9s} vs {a:9s} ΔTP {bs['d_tp']['mean']:+.0f} [{bs['d_tp']['lo']:+.0f},{bs['d_tp']['hi']:+.0f}] "
                  f"ΔPR {bs['d_pr']['mean']:+.4f} [{bs['d_pr']['lo']:+.4f},{bs['d_pr']['hi']:+.4f}]", flush=True)
        res["leads"][str(lead)] = L
    # run metadata (rounds, blend)
    meta = {}
    for p in sorted(RUNS.glob("*.pkl")):
        if p.name.startswith("smoke_"):
            continue
        r = pickle.loads(p.read_bytes())
        meta[p.stem] = {k: r.get(k) for k in ("rounds", "coefs", "alpha", "platt", "tune_pr_auc", "comp_tune_pr", "base_tune_pr", "elapsed_s")}
        meta[p.stem]["top_features"] = (r.get("top_features") or [])[:8]
    res["runs"] = meta
    res["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(res)
    print(f"[eval] DONE -> {OUT_JSON}, {OUT_MD} ({res['elapsed_s']}s)", flush=True)


def write_report(r: dict[str, Any]) -> None:
    L = ["# LƯỚI 0,1° — LẦN TRAIN ĐẦU TIÊN: KIẾN TRÚC 0,25° (M1_v5 + REFIT E1) SO VỚI CÔNG THỨC v5.0", "",
         "- **Nhãn:** cháy đúng vào ngày mục tiêu T = t0 + lead (định nghĩa của gói 0,1°). Lead 1–3. 2.793 ô, 153 đặc trưng v5.",
         "- **Fold:** A = train 2012-03→2021, tinh chỉnh 2022, test giả 2023 · B = train →2022, tinh chỉnh 2023, test giả 2024. "
         "Test thật (2025→) **không dùng**. Khí hậu cháy luôn dùng bản bỏ năm của chính dòng (LOYO).",
         "- **B0** = công thức v5.0 (một LightGBM cho lead 1–3, trọng số vùng 0,5). **S0/S1** = bộ trộn M1_v5 của 0,25° "
         "(LGBM + LGBM cháy mới ×2 + XGB + CatBoost + LR; hệ số trộn, alpha, Platt trên trọn năm tinh chỉnh), mỗi lead một bộ. "
         "S0: không có nền. S1: học phần sửa trên logit khí hậu cháy. **refit** = train lại trên train + tinh chỉnh với số vòng ×2 (E1).",
         "- **KPI:** số ô đúng (TP) ở ngân sách FP = số FP mà B0 tạo ra trên năm test giả, tại ngưỡng F1 chọn trên năm tinh chỉnh. "
         "Bootstrap ghép cặp theo ngày, **gộp 2023 + 2024**. Chấp nhận khi CI ΔTP > 0 ở cả 3 lead.", ""]
    if "repro" in r:
        x = r["repro"]
        L += [f"**Kiểm tra tái lập v5.0:** B0 trên đúng cửa sổ của v5.0 (train →2023, val 2024) cho PR-AUC lead 1 = "
              f"`{x['val2024_lead1_pr_iso']}` (isotonic) / `{x['val2024_lead1_pr_raw']}` (thô). Báo cáo gốc: `{x['reference']}`. "
              f"Số vòng: `{x['rounds']}`.", ""]
    for lead, Ld in r["leads"].items():
        L += [f"## Lead {lead}", ""]
        for fold, F in Ld["folds"].items():
            L += [f"**Fold {fold} (test giả {EVAL_YEAR[fold]})**: {F['positives']:,} ô-ngày cháy, ngân sách `{F['fp_budget']:,}` FP "
                  f"(B0 ≈ {F['b0_alerts_per_day']} cảnh báo/ngày).", "",
                  "| Mô hình | PR-AUC | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · prec · recall · recall mới · recall Bắc |",
                  "|---|---|---|---|---|---|"]
            for v, x in F["variants"].items():
                o = x["op"]
                ops = f"{o['alerts_per_day']} · {o['precision']} · {o['recall']} · {o['recall_new']} · {o['recall_north']}" if o else "—"
                L.append(f"| `{v}` | {x['pr_auc']:.4f} | {x['pr_auc_new']:.4f} | {x['pr_auc_north']:.4f} | **{x['tp_at_budget']:,}** | {ops} |")
            L.append("")
        P = Ld.get("pooled")
        if P:
            L += [f"**Gộp 2023 + 2024** ({P['n_days']} ngày, ngân sách {P['fp_per_day']} FP/ngày):", "",
                  "| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |", "|---|---|---|"]
            for c in P["comparisons"]:
                ok = "✅" if c["d_tp"]["lo"] > 0 else ("❌" if c["d_tp"]["hi"] < 0 else "≈")
                L.append(f"| {c['label']} (`{c['b']}` − `{c['a']}`) | {c['d_tp']['mean']:+.0f} [{c['d_tp']['lo']:+.0f}, {c['d_tp']['hi']:+.0f}] {ok} | "
                         f"{c['d_pr']['mean']:+.4f} [{c['d_pr']['lo']:+.4f}, {c['d_pr']['hi']:+.4f}] |")
            L.append("")
    # acceptance matrix
    L += ["## Ma trận chấp nhận (CI ΔTP > 0 ở cả 3 lead)", "", "| So sánh | Lead 1 | Lead 2 | Lead 3 | Kết luận |", "|---|---|---|---|---|"]
    for b, a, label in COMPARISONS:
        cells, ok = [], 0
        for lead in ("1", "2", "3"):
            c = next((c for c in r["leads"].get(lead, {}).get("pooled", {}).get("comparisons", []) if c["b"] == b and c["a"] == a), None)
            if c is None:
                cells.append("—")
                continue
            ok += c["d_tp"]["lo"] > 0
            cells.append(f"{c['d_tp']['mean']:+.0f} {'✅' if c['d_tp']['lo'] > 0 else '❌'}")
        L.append(f"| {label} | " + " | ".join(cells) + f" | {'**ĐẠT**' if ok == 3 else f'{ok}/3'} |")
    L += ["", "## Thông số các lần chạy", "", "| Job | Số vòng | Hệ số trộn (lgb, lgb_mới, xgb, cat, lr) | alpha | PR tinh chỉnh | Thời gian (s) |", "|---|---|---|---|---|---|"]
    for k, m in r.get("runs", {}).items():
        co = ", ".join(f"{c:.2f}" for c in m["coefs"]) if m.get("coefs") else "—"
        L.append(f"| `{k}` | {m.get('rounds')} | {co} | {m.get('alpha') or '—'} | {m.get('tune_pr_auc') or '—'} | {m.get('elapsed_s')} |")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
