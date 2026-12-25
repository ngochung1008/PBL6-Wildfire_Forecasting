"""Phase 0.5 (Stage 05 v6): Error anatomy of the v5.6 champions (M1 FIRMS / M2 UNION) — CPU.

Answers, per horizon, on Val (2024-07..2025-06) AND Test (2025-07..2026-11):
  1. FP anatomy at the operating tiers (WATCH = Val-F1, WARNING, CRITICAL), priority-ordered buckets:
       mcd_verified  – MCD64A1 burn scar within ±3 d (fire really happened, FIRMS missed it)
       late_fire     – same cell burns 1–2 days AFTER the horizon window (timing miss)
       neighbor_fire – a 3x3 neighbour burns inside the window (0.25° placement miss)
       obscured      – every target day was unobservable (MOD14A1 clear fraction < OBS_MIN; proxy if absent)
       true_fp       – none of the above
  2. FN anatomy: persistent vs fresh, isolated ignitions without any precursor, near-threshold misses.
  3. Observability effect on the label itself: P(FIRMS=1 | regime, target-day observability).
  4. Calibration-in-the-large per split / month (prior shift 8.8% → 6.8% → 5.5%).
  5. Noise floor: day-block bootstrap CIs of PR-AUC & TP@FP_ref, and paired M2−M1 deltas.

Inputs : data/05_multimodal_fusion/analysis/v56_preds_val_test.parquet (+ _meta.json) from 04a
         data/04_weather_risk_forecasting/external/mod14a1_observability_daily_460grid_2022h2_2026.parquet (optional)
Outputs: data/05_multimodal_fusion/analysis/phase0_error_analysis.json
         reports/STAGE05_V6_PHASE0_ERROR_ANALYSIS.md
"""

from __future__ import annotations

import json
import warnings
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v6 as ev  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AN_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "analysis"
PRED_PQ = AN_DIR / "v56_preds_val_test.parquet"
PRED_META = AN_DIR / "v56_preds_meta.json"
OBS_PQ = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external" / "mod14a1_observability_daily_460grid_2022h2_2026.parquet"
OUT_JSON = AN_DIR / "phase0_error_analysis.json"
OUT_MD = PROJECT_ROOT / "reports" / "STAGE05_V6_PHASE0_ERROR_ANALYSIS.md"

K_DAYS = {"24h": 1, "48h": 2, "72h": 3}
OBS_MIN = 0.30          # cell-day considered observable if >= 30% of its 1 km pixels were clear (either sensor)
N_BOOT = 300
FP_BUCKETS = ("mcd_verified", "late_fire", "neighbor_fire", "obscured", "true_fp")


def build_adj(grids: list[str]) -> np.ndarray:
    c = np.array([[int(g.split("_")[2]) / 100.0, int(g.split("_")[3]) / 100.0] for g in grids], dtype=np.float32)
    return ((np.abs(c[:, :1] - c[:, :1].T) <= 0.26) & (np.abs(c[:, 1:] - c[:, 1:].T) <= 0.26)).astype(np.float32)


def load_observability(dates: list[str], grids: list[str], df: pd.DataFrame) -> tuple[np.ndarray, str]:
    """obs[i, g] = clear fraction on CALENDAR day dates[i] (+ extra trailing days appended)."""
    n_d, n_g = len(dates), len(grids)
    if OBS_PQ.exists():
        o = pd.read_parquet(OBS_PQ)
        o = o[o["grid_id"].isin(grids)]
        npx = np.maximum(o["terra_npx"].to_numpy(), o["aqua_npx"].to_numpy())
        fr_t = np.where(o["terra_npx"] > 0, o["terra_obs"] / np.maximum(o["terra_npx"], 1), np.nan)
        fr_a = np.where(o["aqua_npx"] > 0, o["aqua_obs"] / np.maximum(o["aqua_npx"], 1), np.nan)
        o = o.assign(obs=np.where(npx > 0, np.fmax(fr_t, fr_a), np.nan))
        piv = o.pivot(index="obs_date", columns="grid_id", values="obs").reindex(index=dates, columns=grids)
        return piv.to_numpy(dtype=np.float32), "MOD14A1/MYD14A1 FireMask clear fraction (max Terra, Aqua)"
    # Proxy fallback: weather-based cloud flag of that calendar day (rh_min>82 | rain>5 | ssrd<110)
    cl = df.pivot(index="issue_date", columns="grid_id", values="cloud_obscured").reindex(index=dates, columns=grids)
    return (1.0 - cl.to_numpy(dtype=np.float32)), "PROXY cloud_obscured (weather-based; MOD14A1 not yet available)"


def fp_fn_anatomy(alert: np.ndarray, y: np.ndarray, flags: dict[str, np.ndarray], fresh: np.ndarray,
                  p: np.ndarray, th: float, ctx: dict[str, np.ndarray]) -> dict[str, Any]:
    fp = alert & (y == 0)
    tp = alert & (y == 1)
    fn = (~alert) & (y == 1)
    rem = fp.copy()
    buckets: dict[str, Any] = {}
    for b in FP_BUCKETS[:-1]:
        hit = rem & flags[b]
        buckets[b] = {"n": int(hit.sum()), "persistent": int((hit & ~fresh).sum()), "fresh": int((hit & fresh).sum())}
        rem &= ~hit
    buckets["true_fp"] = {"n": int(rem.sum()), "persistent": int((rem & ~fresh).sum()), "fresh": int((rem & fresh).sum())}
    n_fp = max(int(fp.sum()), 1)
    for b in buckets.values():
        b["pct_of_fp"] = round(b["n"] / n_fp * 100.0, 2)
    any_flag = {b: int((fp & flags[b]).sum()) for b in FP_BUCKETS[:-1]}  # non-exclusive

    isolated = fresh & (ctx["nb7"] == 0) & (ctx["nb5x5_3d"] == 0) & (ctx["eco1"] <= 0)
    near = fn & (p >= 0.5 * th)
    fn_out = {
        "n": int(fn.sum()),
        "persistent": int((fn & ~fresh).sum()),
        "fresh": int((fn & fresh).sum()),
        "fresh_isolated_no_precursor": int((fn & isolated).sum()),
        "near_threshold_p_ge_half_th": int(near.sum()),
        "p_below_0.05": int((fn & (p < 0.05)).sum()),
    }
    tot_al = int(alert.sum())
    adj_tp = int(tp.sum()) + buckets["mcd_verified"]["n"] + buckets["late_fire"]["n"] + buckets["neighbor_fire"]["n"]
    return {
        "th": round(float(th), 4), "alerts": tot_al, "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
        "tp_persistent": int((tp & ~fresh).sum()), "tp_fresh": int((tp & fresh).sum()),
        "fp_persistent": int((fp & ~fresh).sum()), "fp_fresh": int((fp & fresh).sum()),
        "precision_firms": round(int(tp.sum()) / max(tot_al, 1) * 100.0, 2),
        "precision_tolerant": round(adj_tp / max(tot_al, 1) * 100.0, 2),
        "precision_tolerant_excl_obscured": round(adj_tp / max(tot_al - buckets["obscured"]["n"], 1) * 100.0, 2),
        "fp_buckets": buckets, "fp_flags_nonexclusive": any_flag, "fn_anatomy": fn_out,
    }


def main() -> None:
    warnings.filterwarnings("ignore", message="All-NaN slice")
    t0 = time.time()
    df = pd.read_parquet(PRED_PQ)
    meta = json.loads(PRED_META.read_text(encoding="utf-8"))
    df["issue_date"] = df["issue_date"].astype(str)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    grids = sorted(df["grid_id"].unique().tolist())
    dates = sorted(df["issue_date"].unique().tolist())
    n_g, n_d = len(grids), len(dates)
    assert n_g * n_d == len(df), "val+test must form a dense contiguous lattice"
    adj = build_adj(grids)

    # Calendar days needed: issue days + up to 5 trailing days for target / late windows
    last = pd.Timestamp(dates[-1])
    cal = dates + [(last + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, 6)]
    obs_cal, obs_src = load_observability(cal, grids, df)
    print(f"[0.5] lattice {n_d} days x {n_g} grids | observability source: {obs_src}", flush=True)

    D = lambda c: ev.to_dense(df, c, n_g)  # noqa: E731
    split = D("split")[:, 0]
    fresh_d = D("is_fresh_regime").astype(np.float32) == 1.0
    # F[i] = FIRMS fire on calendar day i+1 (== 24h label of issue day i)
    F = D("gt_forecast_risk_24h").astype(np.int8)
    F_ext = np.vstack([F, np.zeros((5, n_g), dtype=np.int8)])
    mcd_n3 = D("mcd64_near_3d_px1").astype(np.int8)
    mcd_cov = (np.asarray(dates) <= ev.UNION_TEST[1])[:, None] & np.ones((1, n_g), dtype=bool)
    ctx = {"nb7": D("neighbor_3x3_fire_lag1_7d").astype(np.float32), "nb5x5_3d": D("nb5x5_fire_3d").astype(np.float32),
           "eco1": D("eco_fire_1d").astype(np.float32)}

    label_check: dict[str, float] = {}
    results: dict[str, Any] = {"observability_source": obs_src, "obs_min_clear_frac": OBS_MIN,
                               "lattice": {"days": n_d, "grids": n_g}, "horizons": {}}

    # ---- 3. Observability effect on the label itself (24h, target day = issue+1) ----
    obs_t1 = obs_cal[1:n_d + 1]
    lab_eff: dict[str, Any] = {}
    for sp in ("val", "test"):
        m_sp = (split == sp)[:, None] & np.ones((1, n_g), dtype=bool)
        gate = (D("forest_prob").astype(np.float32) >= 0.15) & D("is_forest_eligible").astype(bool)
        rain1 = D("nwp_rain_t1").astype(np.float32)
        eff = {}
        for reg_name, reg in (("persistent", ~fresh_d), ("fresh", fresh_d)):
            for o_name, o_m in (("observable", obs_t1 >= OBS_MIN), ("obscured", obs_t1 < OBS_MIN)):
                for r_name, r_m in (("any_rain", np.ones_like(rain1, dtype=bool)), ("nwp_rain_t1_lt1mm", rain1 < 1.0)):
                    m = m_sp & gate & reg & o_m & r_m & ~np.isnan(obs_t1)
                    eff[f"{reg_name}|{o_name}|{r_name}"] = {"n": int(m.sum()), "p_firms_24h": round(float(F[m].mean()), 4) if m.sum() else None}
        eff["obscured_share_of_gated_rows"] = round(float(((obs_t1 < OBS_MIN) & m_sp & gate).sum() / max((m_sp & gate).sum(), 1)), 4)
        lab_eff[sp] = eff
    results["label_observability_effect_24h"] = lab_eff

    for h in ev.HORIZONS:
        k = K_DAYS[h]
        Y = D(f"gt_forecast_risk_{h}").astype(np.int8)
        win = np.max(np.stack([F_ext[j:j + n_d] for j in range(k)]), axis=0)
        label_check[h] = round(float((win == Y).mean()), 6)
        late = np.max(np.stack([F_ext[k + j:k + j + n_d] for j in (0, 1)]), axis=0)
        nb = ev.neighbor_max(Y, adj, include_self=False)
        win_obs = np.nanmax(np.stack([obs_cal[1 + j:1 + j + n_d] for j in range(k)]), axis=0)
        flags_d = {
            "mcd_verified": (mcd_n3 == 1) & mcd_cov,
            "late_fire": late == 1,
            "neighbor_fire": nb == 1,
            "obscured": np.nan_to_num(win_obs, nan=1.0) < OBS_MIN,
        }
        hm = meta["horizons"][h]
        h_out: dict[str, Any] = {"label_window_consistency": label_check[h]}
        for tag in ("m1", "m2"):
            P = D(f"p_{tag}_{h}").astype(np.float32)
            th_w = float(hm[tag]["th_watch_valF1"])
            tiers = {"WATCH": th_w}
            if tag == "m1":
                tiers.update({"WARNING": float(hm["m1"]["tiers"]["warning"]), "CRITICAL": float(hm["m1"]["tiers"]["critical"])})
            t_out: dict[str, Any] = {}
            for sp in ("val", "test"):
                rows = split == sp
                y = Y[rows].ravel(); p = P[rows].ravel(); fr = fresh_d[rows].ravel()
                fl = {b: v[rows].ravel() for b, v in flags_d.items()}
                cx = {c: v[rows].ravel() for c, v in ctx.items()}
                sp_out = {}
                for tn, tv in tiers.items():
                    sp_out[tn] = fp_fn_anatomy(p >= tv, y, fl, fr, p, tv, cx)
                # Random-alert baseline for the tolerant precision: is "near-miss" informative or just
                # the base rate of having a burning neighbour / a later fire during the fire season?
                g = p > 0
                tol = fl["mcd_verified"] | fl["late_fire"] | fl["neighbor_fire"]
                base = {}
                for reg, rm in (("all", np.ones_like(fr)), ("persistent", ~fr), ("fresh", fr)):
                    pool = g & rm
                    if pool.sum() == 0:
                        continue
                    yr = float(y[pool].mean())
                    nshare = float(tol[pool & (y == 0)].mean()) if (pool & (y == 0)).any() else 0.0
                    al = (p >= th_w) & rm
                    fp_m = al & (y == 0)
                    base[reg] = {
                        "near_miss_share_of_negatives": round(nshare, 4),
                        "near_miss_share_of_model_fp": round(float(tol[fp_m].mean()), 4) if fp_m.any() else None,
                        "tolerant_prec_random_alerts": round(yr + (1.0 - yr) * nshare, 4),
                        "tolerant_prec_model": round(float(((al & (y == 1)) | (fp_m & tol)).sum() / max(al.sum(), 1)), 4),
                    }
                sp_out["random_alert_baseline_watch"] = base
                # calibration-in-the-large (forest-gated rows only, where the model is active)
                months = np.repeat(np.asarray([d[5:7] for d in np.asarray(dates)[rows]]), n_g)
                sp_out["calibration"] = {
                    "mean_p": round(float(p[g].mean()), 5), "mean_y": round(float(y[g].mean()), 5),
                    "ratio_p_over_y": round(float(p[g].mean() / max(y[g].mean(), 1e-9)), 3),
                    "by_month": {mo: {"mean_p": round(float(p[g & (months == mo)].mean()), 4),
                                      "mean_y": round(float(y[g & (months == mo)].mean()), 4)}
                                 for mo in sorted(set(months.tolist())) if (g & (months == mo)).any()},
                }
                t_out[sp] = sp_out
            h_out[tag] = t_out

        # ---- 5. Noise floor on Test: bootstrap M1 alone + paired M2 − M1 at FP_ref/day ----
        rows = split == "test"
        y = Y[rows].ravel()
        d_rep = np.repeat(np.asarray(dates)[rows], n_g)
        p1 = D(f"p_m1_{h}")[rows].ravel().astype(np.float64)
        p2 = D(f"p_m2_{h}")[rows].ravel().astype(np.float64)
        fpd = ev.FP_REF_M1[h] / ev.TEST_DAYS_REF
        bs = ev.bootstrap_compare(d_rep, y, p1, p2, fp_per_day=fpd, n_boot=N_BOOT, seed=7)
        h_out["bootstrap_test_firms"] = bs
        print(f"  [{h}] window-consistency={label_check[h]} | M1 PR CI {bs['pr_a']} | ΔPR(M2−M1) {bs['d_pr']} | ΔTP@FPref {bs['d_tp']}", flush=True)
        results["horizons"][h] = h_out

    results["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(results)
    print(f"[0.5] DONE -> {OUT_JSON}, {OUT_MD} ({results['elapsed_s']}s)", flush=True)


def write_report(r: dict[str, Any]) -> None:
    L: list[str] = [
        "# STAGE 05 v6 — PHASE 0: GIẢI PHẪU LỖI CỦA CHAMPION v5.6 (M1 FIRMS / M2 UNION)",
        "",
        f"- **Nguồn quan sát vệ tinh (phía nhãn):** {r['observability_source']} — ô-ngày coi là *quan sát được* nếu tỷ lệ pixel quang ≥ `{r['obs_min_clear_frac']:.0%}`.",
        f"- **Lưới:** `{r['lattice']['days']}` ngày × `{r['lattice']['grids']}` ô (Val `2024-07-01..2025-06-30` + Test `2025-07-01..2026-11-13`).",
        "- Prediction được **replay chính xác** từ `models/fusion_v56/multimodal_fusion_v56.joblib` (PR-AUC khớp metrics đã công bố, |Δ| < 2e-5).",
        "- Phân tích trên Test chỉ dùng để **chẩn đoán**; mọi quyết định thiết kế v6 lấy trên Val/CV folds.",
        "- **Giới hạn dữ liệu:** Planetary Computer thiếu granule `MOD14A1/MYD14A1` từ `2025-07` đến giữa `2025-11` (mùa mưa miền Bắc); "
        "ô-ngày thiếu dữ liệu được coi là *quan sát được* (thận trọng → nhóm `obscured` có thể bị đếm thiếu ở đầu Test, không bị thổi phồng).",
        "",
        "## 1. Ảnh hưởng của khả năng quan sát lên chính nhãn FIRMS (24h)",
        "",
        "| Split | Nhóm | Ngày đích | Mưa NWP t+1 | N | P(FIRMS=1) |",
        "|---|---|---|---|---:|---:|",
    ]
    for sp, eff in r["label_observability_effect_24h"].items():
        for key, v in eff.items():
            if key == "obscured_share_of_gated_rows":
                continue
            reg, o, rn = key.split("|")
            L.append(f"| `{sp}` | {reg} | {o} | {rn} | {v['n']:,} | {v['p_firms_24h'] if v['p_firms_24h'] is not None else '—'} |")
        L.append(f"| `{sp}` | *tỷ lệ ô-ngày bị che* | | | | **{eff['obscured_share_of_gated_rows']:.1%}** |")
    L.append("")

    for h, hr in r["horizons"].items():
        L += [f"## Horizon `{h}`", "", f"*Kiểm tra định nghĩa nhãn (cửa sổ ngày ⇔ nhãn {h}): khớp `{hr['label_window_consistency']:.4%}`*", ""]
        for tag, name in (("m1", "M1_v5_CleanBase (FIRMS)"), ("m2", "M2_v56_TrainUnion")):
            L += [f"### {name}", "",
                  "| Split | Tầng | Ngưỡng | Cảnh báo | TP | FP | FN | FP đang cháy / mới | Prec FIRMS | Prec dung sai* | Prec dung sai, bỏ ô bị che |",
                  "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
            for sp in ("val", "test"):
                for tn, x in hr[tag][sp].items():
                    if tn in ("calibration", "random_alert_baseline_watch"):
                        continue
                    L.append(f"| `{sp}` | `{tn}` | {x['th']} | {x['alerts']:,} | {x['tp']:,} | {x['fp']:,} | {x['fn']:,} | {x['fp_persistent']:,} / {x['fp_fresh']:,} | "
                             f"{x['precision_firms']}% | {x['precision_tolerant']}% | {x['precision_tolerant_excl_obscured']}% |")
            L += ["", "**Phân rã FP tại WATCH (theo thứ tự ưu tiên, loại trừ lẫn nhau):**", "",
                  "| Split | `mcd_verified` | `late_fire` | `neighbor_fire` | `obscured` | `true_fp` |", "|---|---:|---:|---:|---:|---:|"]
            for sp in ("val", "test"):
                b = hr[tag][sp]["WATCH"]["fp_buckets"]
                L.append("| `" + sp + "` | " + " | ".join(f"{b[k]['n']:,} ({b[k]['pct_of_fp']}%)" for k in FP_BUCKETS) + " |")
            L += ["", "**Đối chứng: precision dung sai của model vs cảnh báo ngẫu nhiên (cùng nhóm, trong forest gate, WATCH):**", "",
                  "| Split | Nhóm | % mẫu âm có 'gần đúng' (nền) | % FP của model có 'gần đúng' | Prec dung sai — ngẫu nhiên | Prec dung sai — model |",
                  "|---|---|---:|---:|---:|---:|"]
            for sp in ("val", "test"):
                for reg, x in hr[tag][sp]["random_alert_baseline_watch"].items():
                    L.append(f"| `{sp}` | {reg} | {x['near_miss_share_of_negatives']:.1%} | {x['near_miss_share_of_model_fp']:.1%} | "
                             f"{x['tolerant_prec_random_alerts']:.1%} | **{x['tolerant_prec_model']:.1%}** |")
            L += ["", "**Phân rã FN tại WATCH:**", "",
                  "| Split | FN | đang cháy | mới | mới & cô lập (không tiền tố) | gần ngưỡng (p ≥ th/2) | p < 0.05 |", "|---|---:|---:|---:|---:|---:|---:|"]
            for sp in ("val", "test"):
                f = hr[tag][sp]["WATCH"]["fn_anatomy"]
                L.append(f"| `{sp}` | {f['n']:,} | {f['persistent']:,} | {f['fresh']:,} | {f['fresh_isolated_no_precursor']:,} | {f['near_threshold_p_ge_half_th']:,} | {f['p_below_0.05']:,} |")
            L += ["", "**Hiệu chuẩn tổng (ô trong forest gate):**", ""]
            for sp in ("val", "test"):
                c = hr[tag][sp]["calibration"]
                L.append(f"- `{sp}`: mean p = `{c['mean_p']}` vs tỷ lệ cháy thật = `{c['mean_y']}` → p/y = **`{c['ratio_p_over_y']}`**")
            L.append("")
        bs = hr["bootstrap_test_firms"]
        L += ["### Ngưỡng nhiễu (bootstrap theo ngày, Test FIRMS, "
              f"`{bs['n_boot']}` lần, FP budget = `{bs['fp_per_day']:.2f}`/ngày)", "",
              f"- `M1` PR-AUC: `{bs['pr_a']['mean']}` [95% CI `{bs['pr_a']['lo']}`..`{bs['pr_a']['hi']}`] — TP@FP_ref: `{bs['tp_a']['mean']:.0f}` [`{bs['tp_a']['lo']:.0f}`..`{bs['tp_a']['hi']:.0f}`]",
              f"- Paired `M2 − M1`: ΔPR `{bs['d_pr']['mean']:+.5f}` [`{bs['d_pr']['lo']:+.5f}`..`{bs['d_pr']['hi']:+.5f}`], ΔTP `{bs['d_tp']['mean']:+.1f}` [`{bs['d_tp']['lo']:+.0f}`..`{bs['d_tp']['hi']:+.0f}`]",
              ""]
    # ---- Auto-generated conclusions (numbers pulled from the results, Test, M1, WATCH) ----
    def _w(h: str) -> dict[str, Any]:
        return r["horizons"][h]["m1"]["test"]["WATCH"]
    L += ["## Kết luận Phase 0 (Test, `M1`, tầng WATCH) → điều chỉnh kế hoạch v6", ""]
    obs_pct = ", ".join(f"`{h}` {_w(h)['fp_buckets']['obscured']['pct_of_fp']}%" for h in r["horizons"])
    near_pct = ", ".join(
        f"`{h}` {round(sum(_w(h)['fp_buckets'][b]['pct_of_fp'] for b in ('mcd_verified', 'late_fire', 'neighbor_fire')), 1)}%"
        for h in r["horizons"])
    true_pct = ", ".join(f"`{h}` {_w(h)['fp_buckets']['true_fp']['n']:,} ({_w(h)['fp_buckets']['true_fp']['pct_of_fp']}%)" for h in r["horizons"])
    pyr = ", ".join(f"`{h}` {r['horizons'][h]['m1']['test']['calibration']['ratio_p_over_y']}" for h in r["horizons"])
    near_fn = ", ".join(
        f"`{h}` {round(_w(h)['fn_anatomy']['near_threshold_p_ge_half_th'] / max(_w(h)['fn_anatomy']['n'], 1) * 100, 1)}%"
        for h in r["horizons"])
    iso_fn = ", ".join(
        f"`{h}` {round(_w(h)['fn_anatomy']['fresh_isolated_no_precursor'] / max(_w(h)['fn_anatomy']['n'], 1) * 100, 1)}%"
        for h in r["horizons"])
    noise = ", ".join(
        f"`{h}` ±{(r['horizons'][h]['bootstrap_test_firms']['d_tp']['hi'] - r['horizons'][h]['bootstrap_test_firms']['d_tp']['lo']) / 2:.0f} TP"
        for h in r["horizons"])
    L += [
        f"1. **Mây KHÔNG phải nguồn FP chính.** FP mà mọi ngày đích đều bị mây che: {obs_pct}. "
        "→ Hạ ưu tiên E2 (loss có tính khả năng quan sát); mây chỉ còn đáng kể ở mức nhãn trong nhóm đang cháy.",
        f"2. **Phần lớn FP là 'gần đúng'** (vết cháy MCD64A1 / cháy trễ 1–2 ngày / cháy ở ô lân cận 3×3): {near_pct}, "
        "cao hơn hẳn mức nền của cảnh báo ngẫu nhiên (bảng đối chứng). FP thật sự (`true_fp`): " + true_pct + ". "
        "→ Đòn bẩy lớn nhất để tăng TP ô-chính-xác & giảm FP là **định vị đúng ô trong cụm cháy và đúng ngày** "
        "(E5 stacking không gian–thời gian, đặc trưng vị trí điểm nóng trong ô × hướng gió, nhịp cháy ngắt quãng).",
        f"3. **Lệch prior trên Test:** mean p / tỷ lệ cháy thật = {pyr} (Val = 1.0 do Platt fit trên Val). "
        "→ E1b/E1c (trọng số gần đây, hiệu chỉnh intercept cuốn chiếu) giúp ngưỡng chọn trên Val không báo dư.",
        f"4. **FN có tín hiệu học được:** FN gần ngưỡng (p ≥ th/2): {near_fn}; FN cháy mới cô lập không tiền tố chỉ {iso_fn}. "
        "→ Cải thiện xếp hạng (refit dữ liệu mới E1a, tuning E7) có thể lật được một phần lớn FN.",
        f"5. **Ngưỡng nhiễu so sánh cặp** (nửa độ rộng CI 95% của ΔTP@FP_ref, M2−M1): {noise}. "
        "→ Tiêu chí nghiệm thu v6: ΔTP@FP_ref có CI 95% (bootstrap theo ngày, paired) không chứa 0.",
        "",
    ]
    L += ["---", "*`Prec dung sai`: coi các FP thuộc `mcd_verified`, `late_fire`, `neighbor_fire` là đúng. "
          "Cột cuối loại thêm các cảnh báo mà mọi ngày đích đều bị mây che (không thể kiểm chứng bằng FIRMS).*"]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
