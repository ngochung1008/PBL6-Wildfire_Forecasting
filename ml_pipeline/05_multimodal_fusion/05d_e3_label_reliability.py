"""Phase 1 / E3 (Stage 05 v6): LABEL RELIABILITY — down-weight negatives that are probably not real negatives.

Phase 0 / E5 facts this builds on:
  * ~82–84% of FPs are near-misses: MCD64A1 burn scar FIRMS missed, same cell burns 1–2 days after the
    window, or a 3x3 neighbour burns inside the window.
  * E5: no feature can separate those near-misses from TPs (in-year OOF gain ≈ 0) → for the learner they
    behave like LABEL NOISE. Hard 0-labels on them push the risk surface down exactly where fires are.

Negative-row flags (training-side only, never a feature, never touch the evaluation labels):
  f_mcd_{h}   y=0 but MCD64A1 maps >=1 burned 500 m pixel inside the horizon window (FIRMS miss → mislabel)
  f_late_{h}  y=0 but the same cell has FIRMS fire 1–2 days after the window (timing noise)
  f_nb_{h}    y=0 but a 3x3 neighbour has FIRMS fire inside the window (0.25° placement noise)

Variants (each run twice, exactly like E1):
  tuned  : fit 2022H2–2023H1 (weighted) → early stop / blend / Platt on 2023H2–2024H1 with STRICT unweighted
           labels → apply to pseudo-test 2024H2–2025H1.            compared (paired) with E1 `P0`
  refit  : refit 2022H2–2024H1 (weighted), fixed rounds = own tuned best_iter x 2.0, coefs/alpha/Platt
           transferred → pseudo-test.                               compared (paired) with E1 `P1_m200`
  E3_mcd0   : f_mcd -> w=0.001 (treat as unknown)
  E3_nm50   : f_late | f_nb -> 0.5
  E3_nm25   : f_late | f_nb -> 0.25
  E3_all25  : f_mcd -> 0.001, f_late | f_nb -> 0.25

KPI: TP at the E1 FP budget (strict FIRMS labels) + the operational point (FP/day target chosen on the
tune year, as E1). Acceptance = CI of ΔTP > 0 at all 3 horizons on the REFIT comparison.

Compute: L1 training on Modal (reuses the E1 worker `05a.run_variant`, which honours spec["neg_w"]);
flags + evaluation on local CPU. Nothing >= 2025-07-01 is uploaded; flags whose window could reach the
real Test (issue_date > 2025-06-25) are zeroed.

Outputs: data/05_multimodal_fusion/v6/e3_negflags_2022h2_2025h1.parquet, e3_preds.parquet, e3_eval.json,
         reports/STAGE05_V6_E3_LABEL_RELIABILITY_REPORT.md
"""

from __future__ import annotations

import importlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import eval_v6 as ev  # noqa: E402

e1 = importlib.import_module("05a_e1_protocol_modal")  # Modal app + worker (honours spec["neg_w"])

PROJECT_ROOT = _HERE.parents[2]
V6_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "v6"
FLAGS_PQ = V6_DIR / "e3_negflags_2022h2_2025h1.parquet"
E1_PREDS = V6_DIR / "e1_preds.parquet"
E1_EVAL = V6_DIR / "e1_eval.json"
E3_CACHE = V6_DIR / "e3_runs_cache.pkl"
OUT_PREDS = V6_DIR / "e3_preds.parquet"
OUT_JSON = V6_DIR / "e3_eval.json"
OUT_MD = PROJECT_ROOT / "reports" / "STAGE05_V6_E3_LABEL_RELIABILITY_REPORT.md"

K_DAYS = {"24h": 1, "48h": 2, "72h": 3}
FLAG_CUTOFF = "2025-06-25"  # issue_date + k + 2 <= 2025-06-30 for every horizon
REFIT_MULT = 2.0
N_BOOT = 300
ES_VARIANTS: dict[str, dict[str, float]] = {  # round 1: own early stopping (strict-label logloss)
    "E3_mcd0": {"f_mcd": 0.001},
    "E3_nm50": {"f_late": 0.5, "f_nb": 0.5},
    "E3_nm25": {"f_late": 0.25, "f_nb": 0.25},
    "E3_all25": {"f_mcd": 0.001, "f_late": 0.25, "f_nb": 0.25},
}
# round 2: early stopping on strict logloss halts weighted models after 13-30 trees (the re-weighting shifts the
# training prior, logloss on strict labels degrades at once) -> confounds "label weights" with "under-trained".
# *_fx: rounds FIXED to P0's tuned rounds (tuned) and P0 x 2.0 (= P1_m200 refit): only the weights differ.
FX_VARIANTS: dict[str, dict[str, float]] = {
    "E3_nm75_fx": {"f_late": 0.75, "f_nb": 0.75},
    "E3_nm50_fx": {"f_late": 0.5, "f_nb": 0.5},
    "E3_nm25_fx": {"f_late": 0.25, "f_nb": 0.25},
}
VARIANTS = {**ES_VARIANTS, **FX_VARIANTS}
E3FX_CACHE = V6_DIR / "e3fx_runs_cache.pkl"
E1_META = V6_DIR / "e1_runs_meta.json"
SMOKE = "--smoke" in sys.argv
EVAL_ONLY = "--eval-only" in sys.argv


# =============================================================================
# 1. Negative-reliability flags (local CPU)
# =============================================================================
def build_flags() -> pd.DataFrame:
    import v6_data

    keys = pd.read_parquet(e1.MATRIX_PQ, columns=["issue_date", "grid_id"] + [f"gt_forecast_risk_{h}" for h in ev.HORIZONS])
    keys["issue_date"] = keys["issue_date"].astype(str)
    if FLAGS_PQ.exists():
        fl = pd.read_parquet(FLAGS_PQ)
        if len(fl) == len(keys) and (fl["issue_date"].astype(str).to_numpy() == keys["issue_date"].to_numpy()).all():
            return fl
    print("[E3] building negative-reliability flags on the dense lattice (CPU) ...", flush=True)
    df, grids, adj = v6_data.build_feature_frame(include_mcd=True)
    df["issue_date"] = df["issue_date"].astype(str)
    n_g = len(grids)
    dates = df["issue_date"].to_numpy().reshape(-1, n_g)[:, 0]
    F = ev.to_dense(df, "gt_forecast_risk_24h", n_g).astype(np.int8)  # F[i] = FIRMS fire on day i+1
    n_d = F.shape[0]
    F_ext = np.vstack([F, np.zeros((5, n_g), dtype=np.int8)])
    cov = np.nan_to_num(ev.to_dense(df, "mcd64_has_coverage", n_g).astype(np.float32)) == 1
    ok_day = (dates <= FLAG_CUTOFF)[:, None]
    out = {"issue_date": df["issue_date"].to_numpy(), "grid_id": df["grid_id"].astype(str).to_numpy()}
    for h in ev.HORIZONS:
        k = K_DAYS[h]
        Y = ev.to_dense(df, f"gt_forecast_risk_{h}", n_g).astype(np.int8)
        late = np.max(np.stack([F_ext[k + j:k + j + n_d] for j in (0, 1)]), axis=0)
        nb = ev.neighbor_max(Y, adj, include_self=False)
        mcd = np.nan_to_num(ev.to_dense(df, f"mcd64_fire_{h}_px1", n_g).astype(np.float32)) == 1
        neg = (Y == 0) & ok_day
        out[f"f_mcd_{h}"] = (neg & mcd & cov).reshape(-1).astype(np.int8)
        out[f"f_late_{h}"] = (neg & (late == 1)).reshape(-1).astype(np.int8)
        out[f"f_nb_{h}"] = (neg & (nb == 1)).reshape(-1).astype(np.int8)
    dense = pd.DataFrame(out)
    fl = keys[["issue_date", "grid_id"]].merge(dense, on=["issue_date", "grid_id"], how="left", validate="1:1")
    assert len(fl) == len(keys) and fl.isna().sum().sum() == 0
    fl[[c for c in fl.columns if c.startswith("f_")]] = fl[[c for c in fl.columns if c.startswith("f_")]].astype(np.int8)
    assert fl["issue_date"].max() <= e1.LAST_DAY, "LEAK GUARD"
    fl.to_parquet(FLAGS_PQ, index=False, compression="zstd")
    for h in ev.HORIZONS:
        neg = keys[f"gt_forecast_risk_{h}"].to_numpy() == 0
        print(f"  {h}: negatives flagged  mcd {fl[f'f_mcd_{h}'].sum():,}  late {fl[f'f_late_{h}'].sum():,}  "
              f"nb {fl[f'f_nb_{h}'].sum():,}  (of {neg.sum():,} gated negatives)", flush=True)
    return fl


# =============================================================================
# 2. Modal runs
# =============================================================================
def run_modal() -> list[dict[str, Any]]:
    if E3_CACHE.exists() and not SMOKE:
        return pickle.loads(E3_CACHE.read_bytes())
    fcols, lcols = e1.build_and_upload()  # (re)uploads the E1 matrix (leak-guarded)
    print(f"[E3] uploading flags -> Modal Volume '{e1.VOL_NAME}' ...", flush=True)
    with e1.VOL.batch_upload(force=True) as b:
        b.put_file(str(FLAGS_PQ), "/" + Path(e1.VOL_FLAGS).name)
    base = {"feature_cols": fcols, "lin_cols": lcols, "use_gpu": e1.USE_GPU}
    w_tuned = {"fit": e1.WIN["A_train"], "tune": e1.WIN["A_tune"], "eval": e1.WIN["pseudo_test"]}
    w_refit = {"fit": e1.WIN["B_train"], "eval": e1.WIN["pseudo_test"]}
    hs = ("24h",) if SMOKE else ev.HORIZONS
    names = list(ES_VARIANTS)[:1] if SMOKE else list(ES_VARIANTS)
    cap = 30 if SMOKE else 900
    s1 = [{**base, "name": f"{v}_tuned", "h": h, "windows": w_tuned, "cap": cap, "neg_w": VARIANTS[v]} for v in names for h in hs]
    out: list[dict[str, Any]] = []
    with e1.app.run():
        print(f"[E3] stage 1 (tuned): {len(s1)} Modal jobs ...", flush=True)
        r1 = list(e1.run_variant.map(s1, order_outputs=True))
        s2 = []
        for r in r1:
            v = r["name"].replace("_tuned", "")
            rd = {k: max(50, int(round(x * REFIT_MULT))) for k, x in r["rounds"].items()}
            if SMOKE:
                rd = {k: 20 for k in rd}
            s2.append({**base, "name": f"{v}_refit", "h": r["h"], "windows": w_refit, "rounds": rd, "neg_w": VARIANTS[v],
                       "coefs": r["coefs"], "alpha": r["alpha"], "platt": r["platt"]})
        print(f"[E3] stage 2 (refit x{REFIT_MULT}): {len(s2)} Modal jobs ...", flush=True)
        r2 = list(e1.run_variant.map(s2, order_outputs=True))
    out = r1 + r2
    if not SMOKE:
        E3_CACHE.write_bytes(pickle.dumps(out))
    return out


def run_modal_fx() -> list[dict[str, Any]]:
    if E3FX_CACHE.exists():
        return pickle.loads(E3FX_CACHE.read_bytes())
    fcols, lcols = e1.build_and_upload()
    with e1.VOL.batch_upload(force=True) as b:
        b.put_file(str(FLAGS_PQ), "/" + Path(e1.VOL_FLAGS).name)
    meta = json.loads(E1_META.read_text(encoding="utf-8"))
    p0 = {r["h"]: r["rounds"] for r in meta["runs"] if r["name"] == "P0"}
    p1 = {r["h"]: r["rounds"] for r in meta["runs"] if r["name"] == "P1_m200"}
    base = {"feature_cols": fcols, "lin_cols": lcols, "use_gpu": e1.USE_GPU}
    w_tuned = {"fit": e1.WIN["A_train"], "tune": e1.WIN["A_tune"], "eval": e1.WIN["pseudo_test"]}
    w_refit = {"fit": e1.WIN["B_train"], "eval": e1.WIN["pseudo_test"]}
    s1 = [{**base, "name": f"{v}_tuned", "h": h, "windows": w_tuned, "rounds": p0[h], "tune_blend": True, "neg_w": w}
          for v, w in FX_VARIANTS.items() for h in ev.HORIZONS]
    with e1.app.run():
        print(f"[E3fx] stage 1 (P0 rounds, blend on tune): {len(s1)} Modal jobs ...", flush=True)
        r1 = list(e1.run_variant.map(s1, order_outputs=True))
        s2 = [{**base, "name": r["name"].replace("_tuned", "_refit"), "h": r["h"], "windows": w_refit, "rounds": p1[r["h"]],
               "neg_w": FX_VARIANTS[r["name"].replace("_tuned", "")], "coefs": r["coefs"], "alpha": r["alpha"], "platt": r["platt"]}
              for r in r1]
        print(f"[E3fx] stage 2 (P1_m200 rounds): {len(s2)} Modal jobs ...", flush=True)
        r2 = list(e1.run_variant.map(s2, order_outputs=True))
    out = r1 + r2
    E3FX_CACHE.write_bytes(pickle.dumps(out))
    return out


def to_long(results: list[dict[str, Any]]) -> pd.DataFrame:
    keys = pd.read_parquet(e1.MATRIX_PQ, columns=["issue_date", "grid_id"])
    frames = []
    for r in results:
        a, b = r["platt"]
        for part in ("eval", "tune"):
            if f"{part}_rows" not in r:
                continue
            ix = np.asarray(r[f"{part}_rows"], dtype=np.int64)
            z = np.asarray(r[f"{part}_z"], dtype=np.float32)
            frames.append(pd.DataFrame({"variant": r["name"], "h": r["h"], "part": part,
                                        "issue_date": keys["issue_date"].astype(str).to_numpy()[ix],
                                        "grid_id": keys["grid_id"].to_numpy()[ix], "z": z,
                                        "p": (1.0 / (1.0 + np.exp(-(a * z + b)))).astype(np.float32)}))
    return pd.concat(frames, ignore_index=True)


# =============================================================================
# 3. Local evaluation
# =============================================================================
def evaluate(preds: pd.DataFrame, flags: pd.DataFrame, runs: list[dict[str, Any]]) -> dict[str, Any]:
    e1p = pd.read_parquet(E1_PREDS)
    e1p["issue_date"] = e1p["issue_date"].astype(str)
    e1e = json.loads(E1_EVAL.read_text(encoding="utf-8"))
    mx = pd.read_parquet(e1.MATRIX_PQ, columns=["issue_date", "grid_id", "is_fresh_regime"] + [f"gt_forecast_risk_{h}" for h in ev.HORIZONS])
    mx["issue_date"] = mx["issue_date"].astype(str)
    mx = mx.merge(flags, on=["issue_date", "grid_id"], how="left", validate="1:1")
    pseudo = (mx["issue_date"] >= e1.WIN["pseudo_test"][0]) & (mx["issue_date"] <= e1.WIN["pseudo_test"][1])
    tune = (mx["issue_date"] >= e1.WIN["A_tune"][0]) & (mx["issue_date"] <= e1.WIN["A_tune"][1])
    n_days_ev = int(mx.loc[pseudo, "issue_date"].nunique())
    n_days_tu = int(mx.loc[tune, "issue_date"].nunique())
    rounds = {(r["name"], r["h"]): r["rounds"] for r in runs}

    def vec(src: pd.DataFrame, variant: str, h: str, part: str, frame: pd.DataFrame) -> np.ndarray:
        s = src[(src["variant"] == variant) & (src["h"] == h) & (src["part"] == part)][["issue_date", "grid_id", "p"]]
        j = frame[["issue_date", "grid_id"]].merge(s, on=["issue_date", "grid_id"], how="left", validate="1:1")
        assert j["p"].notna().all(), f"missing predictions for {variant} {h} {part}"
        return j["p"].to_numpy(dtype=np.float64)

    res: dict[str, Any] = {"variants": VARIANTS, "refit_mult": REFIT_MULT, "horizons": {}}
    ev_f, tu_f = mx[pseudo].reset_index(drop=True), mx[tune].reset_index(drop=True)
    for h in ev.HORIZONS:
        y, ytu = ev_f[f"gt_forecast_risk_{h}"].to_numpy(np.int32), tu_f[f"gt_forecast_risk_{h}"].to_numpy(np.int32)
        dates = ev_f["issue_date"].to_numpy()
        fr = ev_f["is_fresh_regime"].to_numpy(np.float32) == 1.0
        budget = int(e1e["horizons"][h]["fp_budget_kpi"])
        fpd_target = float(e1e["horizons"][h]["fp_per_day_target_from_tune"])
        flg = {f: ev_f[f"{f}_{h}"].to_numpy() == 1 for f in ("f_mcd", "f_late", "f_nb")}
        p_tu_P0 = vec(e1p, "P0", h, "tune", tu_f)
        baselines = {"tuned": ("P0", vec(e1p, "P0", h, "eval", ev_f), p_tu_P0),
                     "refit": ("P1_m200", vec(e1p, "P1_m200", h, "eval", ev_f), p_tu_P0)}

        def summarize(p: np.ndarray, p_tune_src: np.ndarray) -> dict[str, Any]:
            k = ev.tp_at_fp(y, p, budget)
            alert = p >= k["th"]
            fp = alert & (y == 0)
            mc = fp & flg["f_mcd"]
            la = fp & flg["f_late"] & ~mc
            nb = fp & flg["f_nb"] & ~mc & ~la
            th_op = ev.th_for_fp_per_day(ytu, p_tune_src, n_days_tu, fpd_target)
            op = p >= th_op
            return {"pr": round(float(average_precision_score(y, p)), 5),
                    "pr_fresh": round(float(average_precision_score(y[fr], p[fr])), 5),
                    "pr_persistent": round(float(average_precision_score(y[~fr], p[~fr])), 5),
                    "tp": k["tp"], "fp": k["fp"], "p_over_y": round(float(p.sum() / max(y.sum(), 1)), 3),
                    "ece": round(ev.compute_ece(y, p), 5),
                    "fp_anatomy": {"mcd": int(mc.sum()), "late": int(la.sum()), "nb": int(nb.sum()),
                                   "true_fp": int((fp & ~mc & ~la & ~nb).sum())},
                    "op": {"th": round(th_op, 5), "fp_per_day": round(float((op & (y == 0)).sum() / n_days_ev), 2),
                           "tp": int((op & (y == 1)).sum()), "prec": round(float((op & (y == 1)).sum() / max(op.sum(), 1) * 100), 2)}}

        h_out: dict[str, Any] = {"fp_budget": budget, "fp_per_day_target": fpd_target, "baselines": {}, "variants": {}}
        for mode, (bname, p_b, p_btu) in baselines.items():
            h_out["baselines"][mode] = {"name": bname, **summarize(p_b, p_btu)}
        for v in VARIANTS:
            if not (preds["variant"] == f"{v}_tuned").any():
                continue
            p_vtu = vec(preds, f"{v}_tuned", h, "tune", tu_f)
            for mode, (bname, p_b, _) in baselines.items():
                p_v = vec(preds, f"{v}_{mode}", h, "eval", ev_f)
                bs = ev.bootstrap_compare(dates, y, p_b, p_v, fp_per_day=budget / n_days_ev, n_boot=N_BOOT, seed=17)
                row = {**summarize(p_v, p_vtu), "vs": bname, "d_tp": bs["d_tp"], "d_pr": bs["d_pr"],
                       "rounds": rounds.get((f"{v}_{mode}", h))}
                h_out["variants"][f"{v}_{mode}"] = row
                b = h_out["baselines"][mode]
                print(f"  [{h}] {v + '_' + mode:16s} vs {bname:8s} PR {b['pr']:.5f}→{row['pr']:.5f} Fr {b['pr_fresh']:.4f}→{row['pr_fresh']:.4f} "
                      f"TP@{budget} {b['tp']:,}→{row['tp']:,} ΔTP {bs['d_tp']['mean']:+.0f} [{bs['d_tp']['lo']:+.0f},{bs['d_tp']['hi']:+.0f}] "
                      f"| op FP/d {b['op']['fp_per_day']}→{row['op']['fp_per_day']} TP {b['op']['tp']:,}→{row['op']['tp']:,} | p/y {row['p_over_y']}", flush=True)
        res["horizons"][h] = h_out
    # flag prevalence on training rows (B_train, gated negatives)
    trn = (mx["issue_date"] >= e1.WIN["B_train"][0]) & (mx["issue_date"] <= e1.WIN["B_train"][1])
    res["flag_share_train_negatives"] = {
        h: {f: round(float(mx.loc[trn & (mx[f"gt_forecast_risk_{h}"] == 0), f"{f}_{h}"].mean()), 4) for f in ("f_mcd", "f_late", "f_nb")}
        for h in ev.HORIZONS}
    return res


def write_report(r: dict[str, Any]) -> None:
    L = ["# STAGE 05 v6 — E3: ĐỘ TIN CẬY CỦA NHÃN (GIẢM TRỌNG SỐ NHÃN ÂM KHÔNG ĐÁNG TIN)", "",
         "- **Ý tưởng:** E5 cho thấy các FP \"cận trúng\" không tách được khỏi TP. Với mô hình, chúng hoạt động như **nhiễu nhãn**. "
         "Phạt chúng như nhãn âm chắc chắn sẽ kéo bề mặt rủi ro xuống đúng chỗ có cháy. E3 giảm trọng số các dòng âm đáng ngờ, "
         "**chỉ khi train**. Feature, nhãn chấm điểm và KPI vẫn giữ FIRMS nghiêm ngặt.",
         "- Cờ: `f_mcd` (MCD64A1 thấy vết cháy ≥1 px trong cửa sổ nhưng FIRMS = 0), `f_late` (cùng ô cháy 1–2 ngày sau cửa sổ), "
         "`f_nb` (ô lân cận 3×3 cháy trong cửa sổ). Các dòng có cửa sổ cờ chạm ra ngoài cửa sổ train thì không bị động tới.",
         "- Biến thể: " + "; ".join(f"`{k}` = {', '.join(f'{f}→{w}' for f, w in v.items())}" for k, v in r["variants"].items()) + ".",
         f"- Mỗi biến thể chạy 2 lần như E1: **tuned** (so với `P0`) và **refit ×{r['refit_mult']}** (so với `P1_m200`, protocol đã chọn). "
         "Early-stopping, blend và Platt dùng nhãn nghiêm ngặt, không trọng số.",
         "- Tỷ lệ nhãn âm bị gắn cờ (train 2022H2–2024H1): " + "; ".join(
             f"`{h}` mcd {x['f_mcd'] * 100:.1f}% / trễ {x['f_late'] * 100:.1f}% / lân cận {x['f_nb'] * 100:.1f}%" for h, x in r["flag_share_train_negatives"].items()) + ".",
         ""]
    for h, hr in r["horizons"].items():
        L += [f"## Horizon `{h}` (ngân sách `{hr['fp_budget']:,}` FP; vận hành: mục tiêu `{hr['fp_per_day_target']}` FP/ngày chọn trên năm tinh chỉnh)", "",
              "| Mô hình | PR-AUC | PR mới | PR đang cháy | TP @ ngân sách | ΔTP [CI 95%] | ΔPR [CI 95%] | FP: mcd/trễ/lân cận/thật | Vận hành: FP/ngày · TP · Prec | p/y |",
              "|---|---|---|---|---|---|---|---|---|---|"]

        def line(name: str, x: dict[str, Any], d: dict[str, Any] | None) -> str:
            a = x["fp_anatomy"]
            dt = f"{d['d_tp']['mean']:+.0f} [{d['d_tp']['lo']:+.0f}, {d['d_tp']['hi']:+.0f}] {'✅' if d['d_tp']['lo'] > 0 else '❌'}" if d else "—"
            dp = f"{d['d_pr']['mean']:+.4f} [{d['d_pr']['lo']:+.4f}, {d['d_pr']['hi']:+.4f}]" if d else "—"
            return (f"| {name} | {x['pr']:.5f} | {x['pr_fresh']:.4f} | {x['pr_persistent']:.4f} | **{x['tp']:,}** | {dt} | {dp} | "
                    f"{a['mcd']:,}/{a['late']:,}/{a['nb']:,}/{a['true_fp']:,} | {x['op']['fp_per_day']} · {x['op']['tp']:,} · {x['op']['prec']}% | {x['p_over_y']} |")
        for mode in ("tuned", "refit"):
            b = hr["baselines"][mode]
            L.append(line(f"`{b['name']}` (gốc)", b, None))
            for v, x in hr["variants"].items():
                if v.endswith(mode):
                    L.append(line(f"`{v}`", x, x))
        L.append("")
    # acceptance (refit is the decision comparison)
    L += ["## Ma trận chấp nhận (refit so với `P1_m200`, cần CI ΔTP > 0 ở cả 3 horizon)", "",
          "| Biến thể | 24h | 48h | 72h | Kết luận |", "|---|---|---|---|---|"]
    verdict = {}
    for v in r["variants"]:
        cells, ok = [], 0
        for h, hr in r["horizons"].items():
            x = hr["variants"].get(f"{v}_refit")
            if x is None:
                cells.append("—")
                continue
            ok += x["d_tp"]["lo"] > 0
            cells.append(f"{x['d_tp']['mean']:+.0f} [{x['d_tp']['lo']:+.0f}, {x['d_tp']['hi']:+.0f}] {'✅' if x['d_tp']['lo'] > 0 else '❌'}")
        verdict[v] = ok
        L.append(f"| `{v}` | " + " | ".join(cells) + f" | {'**ĐẠT**' if ok == 3 else f'không đạt ({ok}/3)'} |")
    passed = [v for v, k in verdict.items() if k == 3]
    L += ["", "## Kết luận E3", "",
          (f"- **Đạt:** {', '.join(f'`{v}`' for v in passed)}. Chọn biến thể có ΔTP trung bình lớn nhất cho protocol cuối."
           if passed else "- **Không biến thể nào đạt cả 3 horizon** → giữ nhãn huấn luyện FIRMS nguyên bản (không trọng số)."),
          "- Lưu ý: cờ `f_mcd` dùng MCD64A1 (công bố trễ khoảng 1–2 tháng). Chỉ dùng được khi **train** trên quá khứ, không bao giờ dùng lúc suy luận.",
          ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    flags = build_flags()
    if EVAL_ONLY:
        runs = pickle.loads(E3_CACHE.read_bytes()) + pickle.loads(E3FX_CACHE.read_bytes())
    else:
        runs = run_modal()
    if not SMOKE:
        runs = runs + run_modal_fx()
    if SMOKE:
        for r in runs:
            print(f"  [smoke] {r['name']} {r['h']}: rounds={r['rounds']} eval_pr={r['eval_pr_auc']}")
        print("[E3] SMOKE OK (nothing written)")
        return
    preds = to_long(runs)
    preds.to_parquet(OUT_PREDS, index=False, compression="zstd")
    res = evaluate(preds, flags, runs)
    res["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(res)
    print(f"[E3] DONE -> {OUT_JSON}, {OUT_MD} ({res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
