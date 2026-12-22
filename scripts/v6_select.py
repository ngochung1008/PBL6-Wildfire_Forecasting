"""v6 Chặng C1/C2: chấm và CHỌN mô hình chỉ trên val 2024 (ở máy, $0). Test không được đọc ở đây.

Đầu vào:
  reports/v6/exp/{X*}_val.npz        dự báo thô lead 1, toàn lưới 2024 (từ modal_apps/train_v6.py::fetch)
  data/v4/diag/val_lead1_2024_v6.parquet   v5.0 / v4.2 BẢN PHÁT HÀNH (Chặng B, cùng sai số NWP seed 99)
  data/v4/interim/press_events_v6.parquet  vụ báo chí val (chỉ kiểm tra "không tệ hơn rõ rệt")
Thêm ở máy:
  C1_*  hiệu chỉnh isotonic theo vùng, khớp chéo trong 2024 (khớp tháng chẵn → chấm tháng lẻ và ngược lại)
  S1/S2 stacking hồi quy logistic (theo vùng / chung) trên logit [chính, X4 cháy mới, mốc v4.2] + cờ cháy mới, khớp chéo
Tiêu chí (STAGE_B_PLAN.md mục 5): R̄ = TB recall top 1/2/5/10 % > X0 và cận dưới CI 90 % (bootstrap khối 7 ngày) > 0;
Tây Nguyên top 5 % ≥ X0; cháy mới top 5 % ≥ X0 + 1 điểm; PR-AUC ≥ X0 × 0,995; không vùng nào giảm > 2 điểm top 5 %;
cảnh báo/ngày (ngưỡng F1 trên val) trong ±15 % so với v5.0.
Ghi: reports/v6/C1_RESULTS.md, reports/v6/c1_val_scores.json, data/v4/diag/v6_val_scores.parquet (điểm mọi biến thể)
Chạy: PYTHONIOENCODING=utf-8 python -X utf8 scripts/v6_select.py [--extra X6_combo]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import REGION_NAMES, region_codes_of  # noqa: E402

EXP = ROOT / "reports" / "v6" / "exp"
CACHE = ROOT / "data" / "v4" / "diag" / "val_lead1_2024_v6.parquet"
EVENTS = ROOT / "data" / "v4" / "interim" / "press_events_v6.parquet"
OUT = ROOT / "reports" / "v6"
SCORES = ROOT / "data" / "v4" / "diag" / "v6_val_scores.parquet"
DATE0 = pd.Timestamp("2011-01-01")  # dates[0] của cube
KS = (1, 2, 5, 10, 20)
RBAR_KS = (1, 2, 5, 10)
TN = REGION_NAMES.index("Tây Nguyên")
BASE_EXPS = ["X0_v5base", "X0b_v42ref", "X1_alpha025", "X1b_alpha0", "X2_regseason", "X3_extreme", "X4_newspec",
             "X5_nwpregion"]


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(extra: list[str]) -> tuple[pd.DataFrame, list[str]]:
    c = pd.read_parquet(CACHE, columns=["T", "cell", "y", "ongoing", "p_v5", "p_v42"])
    df = c.rename(columns={"p_v5": "R_v50", "p_v42": "R_v42"})
    have = []
    for n in BASE_EXPS + extra:
        f = EXP / f"{n}_val.npz"
        if not f.is_file():
            print(f"  (thiếu {f.name})")
            continue
        z = np.load(f)
        assert (z["T"].astype(np.int32) == df["T"].to_numpy()).all() and (z["cell"] == df["cell"].to_numpy()).all(), n
        assert (z["y"] == df["y"].to_numpy()).all() and (z["ongoing"] == df["ongoing"].to_numpy()).all(), n
        df[n] = z["pv_raw"]
        if "pv_raw_reginj" in z:
            df[n + "@reginj"] = z["pv_raw_reginj"]
        have.append(n)
    g = load_grid()
    df["region"] = region_codes_of(g)[df["cell"].to_numpy()]
    df["month"] = (DATE0 + pd.to_timedelta(df["T"], unit="D")).dt.month.to_numpy()
    return df, have


# ───────────────────────── các biến thể ghép ở máy (khớp chéo trong 2024) ─────────────────────────
def crossfit(df: pd.DataFrame, fit_apply) -> np.ndarray:
    out = np.empty(len(df), np.float64)
    even = (df["month"] % 2 == 0).to_numpy()
    for fit_m, app_m in ((even, ~even), (~even, even)):
        out[app_m] = fit_apply(df[fit_m], df[app_m])
    return out


def calib_region(df: pd.DataFrame, col: str) -> np.ndarray:
    def fa(a, b):
        res = np.empty(len(b))
        rb = b["region"].to_numpy()
        for r in range(len(REGION_NAMES)):
            ma, mb = (a["region"] == r).to_numpy(), rb == r
            if not mb.any():
                continue
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(a[col].to_numpy()[ma], a["y"].to_numpy()[ma])
            res[mb] = iso.predict(b[col].to_numpy()[mb])
        # phá hoà trong bậc thang isotonic bằng điểm thô (giữ thứ tự trong vùng)
        return res + 1e-7 * b[col].rank(pct=True).to_numpy()
    return crossfit(df, fa)


def stack(df: pd.DataFrame, cols: list[str], by_region: bool) -> np.ndarray:
    def feats(d):
        new = (~d["ongoing"]).to_numpy().astype(np.float64)
        Z = [logit(d[c].to_numpy()) for c in cols]
        Z += [Z[1] * new, new]  # X4 chỉ có nghĩa ở ô chưa cháy
        return np.column_stack(Z)

    def fa(a, b):
        res = np.empty(len(b))
        groups = range(len(REGION_NAMES)) if by_region else [None]
        for r in groups:
            ma = np.ones(len(a), bool) if r is None else (a["region"] == r).to_numpy()
            mb = np.ones(len(b), bool) if r is None else (b["region"] == r).to_numpy()
            if not mb.any():
                continue
            ya = a["y"].to_numpy()[ma]
            if ya.sum() < 30:  # vùng quá ít cháy → mô hình chung
                ma = np.ones(len(a), bool)
                ya = a["y"].to_numpy()
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(feats(a[ma]), ya)
            res[mb] = lr.decision_function(feats(b[mb]))
        return res
    return crossfit(df, fa)


# ───────────────────────── chỉ số ─────────────────────────
def rank_pct(df: pd.DataFrame, col: str, n_cells: int) -> np.ndarray:
    return (df.groupby("T")[col].rank(ascending=False, method="average") / n_cells).to_numpy()


def scores(df: pd.DataFrame, col: str, n_cells: int, n_days: int) -> dict:
    y = df["y"].to_numpy()
    new = y & ~df["ongoing"].to_numpy()
    reg = df["region"].to_numpy()
    pct = rank_pct(df, col, n_cells)
    p = df[col].to_numpy()
    out = {"pr_auc": round(float(average_precision_score(y, p)), 4)}
    for k in KS:
        out[f"top{k}"] = round(float((pct[y] <= k / 100).mean()), 4)
        out[f"top{k}_new"] = round(float((pct[new] <= k / 100).mean()), 4)
    out["rbar"] = round(float(np.mean([out[f"top{k}"] for k in RBAR_KS])), 4)
    out["rbar_new"] = round(float(np.mean([out[f"top{k}_new"] for k in RBAR_KS])), 4)
    out["top5_by_region"] = {REGION_NAMES[r]: round(float((pct[y & (reg == r)] <= 0.05).mean()), 4)
                             for r in range(len(REGION_NAMES)) if (y & (reg == r)).any()}
    out["top5_new_by_region"] = {REGION_NAMES[r]: round(float((pct[new & (reg == r)] <= 0.05).mean()), 4)
                                 for r in range(len(REGION_NAMES)) if (new & (reg == r)).any()}
    # ngưỡng cảnh báo F1 trên val (xác suất hiệu chỉnh isotonic toàn quốc; thứ hạng không đổi)
    pc = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y).predict(p)
    thr = float(best_f1_threshold(y, pc))
    al = pc >= thr
    tp = int((al & y).sum())
    out["alerts_per_day"] = round(float(al.sum() / n_days), 1)
    out["alert_precision"] = round(tp / max(int(al.sum()), 1), 3)
    out["alert_recall"] = round(tp / max(int(y.sum()), 1), 3)
    return out, pct


def block_boot(df: pd.DataFrame, pct_a: np.ndarray, pct_b: np.ndarray, reps: int = 2000, block: int = 7, seed: int = 0):
    """CI 90 % của R̄(a) − R̄(b), bootstrap theo khối 7 ngày liên tiếp (giữ tương quan theo ngày)."""
    y = df["y"].to_numpy()
    T = df["T"].to_numpy()[y]
    days = np.unique(df["T"].to_numpy())
    di = np.searchsorted(days, T)
    nd = len(days)
    pos = np.bincount(di, minlength=nd).astype(np.float64)
    hit_a = np.stack([np.bincount(di, weights=(pct_a[y] <= k / 100), minlength=nd) for k in RBAR_KS])
    hit_b = np.stack([np.bincount(di, weights=(pct_b[y] <= k / 100), minlength=nd) for k in RBAR_KS])
    nb = int(np.ceil(nd / block))
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, nd - block + 1, size=nb)
        idx = (starts[:, None] + np.arange(block)).ravel()[:nd]
        P = pos[idx].sum()
        out[i] = ((hit_a[:, idx].sum(axis=1) - hit_b[:, idx].sum(axis=1)) / P).mean()
    point = float(((hit_a.sum(axis=1) - hit_b.sum(axis=1)) / pos.sum()).mean())
    return round(point, 4), round(float(np.quantile(out, 0.05)), 4), round(float(np.quantile(out, 0.95)), 4)


def press_check(df: pd.DataFrame, pcts: dict[str, np.ndarray]) -> tuple[pd.DataFrame, int]:
    e = pd.read_parquet(EVENTS)
    bad_flags = ("non_forest", "multi_site", "month_only", "approx_date")
    m = ((e["kind"] == "press") & e["dup_of_event_id"].isna() & (e["split"] == "val_2024") & e["in_forest_grid"]
         & (e["http_status"] == 200) & (e["event_id"] != "EV_2024_PHU_QUOC")
         & ~e["flags"].fillna("").str.contains("|".join(bad_flags))
         & (e["geo_level"].isin(["commune", "catalog_coords", "given_coords"])
            | ((e["geo_level"] == "district") & (e["geo_err_km"] <= 12))))
    e = e[m]
    g = load_grid()
    pos = {gid: i for i, gid in enumerate(g["grid_id"].astype(str))}
    key = pd.Series(np.arange(len(df)), index=pd.MultiIndex.from_arrays([df["T"].to_numpy(), df["cell"].to_numpy()]))
    rows = []
    for r in e.itertuples():
        T = int((pd.Timestamp(r.fire_date) - DATE0).days)
        c = pos.get(str(r.grid_id_010))
        if c is None or (T, c) not in key.index:
            continue
        i = key.loc[(T, c)]
        rows.append({"event_id": r.event_id, "sat_detected": r.sat_detected,
                     **{k: round(float(v[i]) * 100, 1) for k, v in pcts.items()}})
    return pd.DataFrame(rows), len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="", help="thí nghiệm thêm (vd. X6_combo)")
    a = ap.parse_args()
    extra = [x for x in a.extra.split(",") if x]
    df, have = load(extra)
    n_cells, n_days = 2793, int(df["T"].nunique())
    print(f"val: {len(df):,} dòng, {int(df['y'].sum()):,} ô-ngày cháy, {n_days} ngày · thí nghiệm: {have}")
    cand = ["R_v50", "R_v42"] + have + [h + "@reginj" for h in have if h + "@reginj" in df]
    # C1: hiệu chỉnh theo vùng trên bản phát hành và các thí nghiệm chính
    for col in ["R_v50", "R_v42", "X0_v5base", "X1b_alpha0"] + [x for x in have if x not in BASE_EXPS and "seed" not in x]:
        if col in df:
            df[f"C1[{col}]"] = calib_region(df, col)
            cand.append(f"C1[{col}]")
    # S1/S2: [mô hình chính tốt nhất (không phải X4), X4 cháy mới, mốc v4.2]
    if {"X4_newspec", "X0b_v42ref"} <= set(have):
        pre = {c: scores(df, c, n_cells, n_days)[0]["rbar"] for c in have if c not in ("X4_newspec", "X0b_v42ref")}
        main_col = max(pre, key=pre.get)
        for tag, byr in (("S1_region", True), ("S2_global", False)):
            name = f"{tag}[{main_col}+X4+X0b]"
            df[name] = stack(df, [main_col, "X4_newspec", "X0b_v42ref"], byr)
            cand.append(name)
    res, pcts = {}, {}
    for c in cand:
        res[c], pcts[c] = scores(df, c, n_cells, n_days)
        print(f"  {c:38s} R̄ {res[c]['rbar']:.4f} top5 {res[c]['top5']:.4f} new5 {res[c]['top5_new']:.4f} "
              f"TN {res[c]['top5_by_region']['Tây Nguyên']:.4f} PR {res[c]['pr_auc']:.4f} al/d {res[c]['alerts_per_day']}",
              flush=True)
    ref = "X0_v5base"
    v50_alerts = res["R_v50"]["alerts_per_day"]
    for c in cand:
        r = res[c]
        if c == ref or ref not in res:
            continue
        x0 = res[ref] if not c.endswith("@reginj") else res.get(ref + "@reginj", res[ref])
        pa = pcts[ref] if not c.endswith("@reginj") else pcts.get(ref + "@reginj", pcts[ref])
        d, lo, hi = block_boot(df, pcts[c], pa)
        drops = {k: round((r["top5_by_region"][k] - x0["top5_by_region"][k]) * 100, 1) for k in r["top5_by_region"]}
        chk = {
            "rbar_gt_x0_ci": lo > 0,
            "tn_ge_x0": r["top5_by_region"]["Tây Nguyên"] >= x0["top5_by_region"]["Tây Nguyên"],
            "new5_ge_x0_plus1": r["top5_new"] >= x0["top5_new"] + 0.01,
            "prauc_ge_x0_m05pct": r["pr_auc"] >= x0["pr_auc"] * 0.995,
            "no_region_drop_gt2": min(drops.values()) >= -2.0,
            "alerts_within_15pct_v50": abs(r["alerts_per_day"] / v50_alerts - 1) <= 0.15,
        }
        r["vs_x0"] = {"ref": ref + ("@reginj" if c.endswith("@reginj") and ref + "@reginj" in res else ""),
                      "d_rbar": d, "ci90": [lo, hi], "region_top5_delta_pts": drops, "checks": chk,
                      "passes_all": all(chk.values()), "tn_ge_v42_release_val": r["top5_by_region"]["Tây Nguyên"] >= 0.4536}
        rv = res["R_v42"]
        r["vs_v42_release"] = {"d_rbar": round(r["rbar"] - rv["rbar"], 4), "d_top5": round(r["top5"] - rv["top5"], 4),
                               "d_new5": round(r["top5_new"] - rv["top5_new"], 4), "d_pr_auc": round(r["pr_auc"] - rv["pr_auc"], 4)}
    pr, n_ev = press_check(df, {c: pcts[c] for c in cand})
    for c in cand:
        if len(pr):
            res[c]["press_val_median_rank_pct"] = float(pr[c].median())
    passing = [c for c in cand if res[c].get("vs_x0", {}).get("passes_all")]
    winner = max(passing, key=lambda c: res[c]["rbar"]) if passing else None
    json.dump({"n_days": n_days, "n_pos": int(df["y"].sum()), "results": res, "passing": passing, "winner": winner,
               "press_val_events": n_ev}, open(OUT / "c1_val_scores.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keep = ["T", "cell"] + [c for c in cand if not c.startswith("R_")]
    df[keep].to_parquet(SCORES, index=False)
    write_md(res, cand, passing, winner, pr, n_ev)
    print(f"đạt mọi tiêu chí: {passing} → bản thắng: {winner}")


def write_md(res, cand, passing, winner, pr, n_ev) -> None:
    L = ["# Chặng C1 (v6): kết quả thí nghiệm trên val 2024 (tự sinh bởi scripts/v6_select.py)", "",
         "Lead 1, toàn lưới 2.793 ô × 366 ngày; thời tiết dự báo = ERA5 + sai số Open-Meteo bốc mẫu seed 99 "
         "(như Chặng B). `R_*` = bản PHÁT HÀNH (cache Chặng B); `X*` = thí nghiệm (huấn luyện lead 1–3, cùng giao thức); "
         "`@reginj` = chấm với sai số NWP bốc theo vùng; `C1[...]` = hiệu chỉnh isotonic theo vùng; `S1/S2` = stacking; "
         "C1/S khớp chéo tháng chẵn ↔ lẻ trong 2024. R̄ = TB recall top 1/2/5/10 %.", "",
         "| biến thể | R̄ | top1 | top2 | top5 | top10 | top20 | cháy mới top5 | Tây Nguyên top5 | PR-AUC | cảnh báo/ngày | ΔR̄ vs X0 [CI 90 %] | đạt? |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cand:
        r = res[c]
        v = r.get("vs_x0")
        ci = f"{v['d_rbar'] * 100:+.2f} [{v['ci90'][0] * 100:+.2f}, {v['ci90'][1] * 100:+.2f}]" if v else "mốc"
        ok = ("**có**" if v["passes_all"] else "không: " + ", ".join(k for k, x in v["checks"].items() if not x)) if v else ""
        L.append(f"| {c} | {r['rbar'] * 100:.2f} | {r['top1'] * 100:.1f} | {r['top2'] * 100:.1f} | {r['top5'] * 100:.1f} | "
                 f"{r['top10'] * 100:.1f} | {r['top20'] * 100:.1f} | {r['top5_new'] * 100:.1f} | "
                 f"{r['top5_by_region']['Tây Nguyên'] * 100:.1f} | {r['pr_auc']:.4f} | {r['alerts_per_day']} | {ci} | {ok} |")
    L += ["", "## Top 5 % theo vùng (điểm %)", "", "| biến thể | " + " | ".join(REGION_NAMES) + " |",
          "|---|" + "---|" * len(REGION_NAMES)]
    for c in cand:
        L.append(f"| {c} | " + " | ".join(f"{res[c]['top5_by_region'].get(k, float('nan')) * 100:.1f}" for k in REGION_NAMES) + " |")
    L += ["", f"## Vụ báo chí val 2024 sạch (n = {n_ev}): phân vị hạng ô chính xác (%, thấp = tốt; ngẫu nhiên = 50)", ""]
    if len(pr):
        L.append(pr.to_markdown(index=False))
        L += ["", "Trung vị: " + ", ".join(f"{c} {pr[c].median():.1f}" for c in cand)]
    L += ["", f"**Đạt mọi tiêu chí so với X0:** {passing or 'không có'}  ", f"**Bản thắng (R̄ cao nhất trong số đạt):** {winner}", ""]
    (OUT / "C1_RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
