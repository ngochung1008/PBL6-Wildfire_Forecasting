"""Honest test evaluation of v4 (2025-01-01 -> last labelled day), natural distribution, every cell-day.

For each lead: v4 fire_core, v4 fire_nwp (simulated forecast errors, lead<=7), baselines
  * climatology      : train-only fire frequency of the cell around the target day-of-year
  * persistence      : recent fire activity at the as-of day
  * nesterov_P       : modified Nesterov P at the as-of day x forest fuel (VN Forest Protection Dept. method)
  * fwi              : Canadian FWI at the as-of day x forest fuel
  * legacy_v3        : previous production model (lead 1-3 only, where available)
Baseline thresholds are chosen on 2024 exactly like v4's. Metrics: PR-AUC, ROC-AUC, Brier skill vs
climatology, F1/precision/recall at the val threshold, daily Top-K recall, same-day 3x3 event matching.
Also: rain_core vs rain climatology (skill vs lead = predictability limit), and a real-forecast check of fire_nwp
on the 16 cells with archived Open-Meteo forecasts.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vnfire.config import MODELS_V4, REPORTS_V4, TEST_START, V4_INTERIM, VAL_END, VAL_START, NWP_MAX_LEAD
from vnfire.eval.metrics import best_f1_threshold, binary_report, event_3x3_report, topk_report
from vnfire.features.samples import FeatureStore
from vnfire.grid import neighbor_matrix
from vnfire.models.forecaster import Forecaster

EVAL_LEADS = (1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90)
PREV_VERSION_DIR = "v4_prev"  # snapshot of the release being replaced (modal snapshot stage), compared in the report


def _log(m: str) -> None:
    print(f"[eval {time.strftime('%H:%M:%S')}] {m}", flush=True)


def baseline_scores(store: FeatureStore, X: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    ix = {n: i for i, n in enumerate(names)}
    clim = X[:, ix["T_clim_ff"]]
    fuel = np.clip(X[:, ix["s_fuel_prob_mean"]], 0, 1)
    return {
        "climatology": clim,
        "persistence": X[:, ix["ff_7d"]] + 0.2 * X[:, ix["nb1_ff_7d"]] + 0.05 * X[:, ix["ff_30d"]] + clim,
        "nesterov_P": np.expm1(X[:, ix["nesterov_log"]]) * fuel,
        "fwi": X[:, ix["fwi"]] * fuel,
    }


def legacy_scores(store: FeatureStore, rows: dict, lead: int) -> np.ndarray | None:
    p = V4_INTERIM / "legacy_v3_weather_risk.parquet"
    if lead > 3 or not p.is_file():
        return None
    col = {1: "weather_risk_24h", 2: "weather_risk_48h", 3: "weather_risk_72h"}[lead]
    lg = pd.read_parquet(p, columns=["grid_id", "issue_date", col])
    gid2c = dict(zip(store.grid["grid_id"], store.grid.index))
    lg["cell"] = lg["grid_id"].map(gid2c)
    lg = lg.dropna(subset=["cell"])
    lg["t0"] = ((lg["issue_date"] - store.dates[0]).dt.days).astype(int)
    key = pd.Series(lg[col].to_numpy(), index=pd.MultiIndex.from_arrays([lg["t0"].to_numpy(), lg["cell"].astype(int).to_numpy()]))
    q = key.reindex(pd.MultiIndex.from_arrays([rows["t0"], rows["cell"]]))
    return q.to_numpy(dtype=np.float64)
    # note: legacy target for 48h/72h is "any fire within the window" -> scored here against the single target day


def evaluate(model_dir: Path = MODELS_V4, out_dir: Path = REPORTS_V4, leads=EVAL_LEADS) -> dict:
    t_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = FeatureStore()
    fc = Forecaster(model_dir)
    fc.bind(store)
    # previous release (snapshot made before retraining) -> scored on exactly the same rows
    prev_dir = Path(model_dir).parent / PREV_VERSION_DIR
    prev = Forecaster(prev_dir).bind(store) if (prev_dir / "meta.json").is_file() else None
    names = store.feature_names()  # column layout of X built by this store
    from vnfire.regions import region_names_of

    regions = region_names_of(store.grid)
    adj = neighbor_matrix(1, include_self=True, g=store.grid)
    last = store.dates[np.nonzero(store.label_valid)[0].max()]
    res: dict = {"test_period": [str(TEST_START), str(last.date())], "leads": {}, "rain": {}, "nwp_real_check": None}
    res["release"] = fc.meta.get("release", "v4")
    res["prev_release"] = (prev.meta.get("release", prev_dir.name) if prev is not None else None)
    pools = V4_INTERIM / "nwp" / "error_pools_2024.parquet"
    inj = None
    if fc.has("fire_nwp") and pools.is_file():
        from vnfire.features.nwp_error import ErrorInjector
        from vnfire.features.nwp_features import inject_nwp

        inj = ErrorInjector(pd.read_parquet(pools), seed=99)

    for k in leads:
        tk = time.perf_counter()
        # ---- baseline thresholds from 2024 (same protocol as v4)
        vrows = store.full_grid_rows(VAL_START, VAL_END, k)
        Xv = store.make_X(vrows["t0"], vrows["cell"], vrows["lead"])
        bthr = {b: best_f1_threshold(vrows["y"], s) for b, s in baseline_scores(store, Xv, names).items()}
        lv = legacy_scores(store, vrows, k)
        if lv is not None:
            mv = ~np.isnan(lv)
            bthr["legacy_v3"] = best_f1_threshold(vrows["y"][mv], lv[mv]) if mv.sum() else 0.5
        del Xv
        # ---- test
        rows = store.full_grid_rows(TEST_START, last, k)
        X = store.make_X(rows["t0"], rows["cell"], rows["lead"])
        y = rows["y"]
        clim = X[:, names.index("T_clim_ff")]
        entry: dict = {"n": int(len(y)), "positives": int(y.sum())}
        p = fc.predict("fire_core", X, k)
        thr = fc.thresholds_for("fire_core", k, regions)[rows["cell"]]  # = ngưỡng phục vụ (toàn quốc hoặc theo vùng)
        rep = binary_report(y, p, thr, p_ref=clim)
        rep["top1pct"] = topk_report(rows["T"], y, p, max(1, store.n_cells // 100))
        rep["top5pct"] = topk_report(rows["T"], y, p, max(1, store.n_cells // 20))
        rep["event_3x3"] = event_3x3_report(rows["T"], rows["cell"], y, (p >= thr).astype(np.float32), adj, store.n_cells)
        entry["v4_fire_core"] = rep
        if prev is not None and prev.has("fire_core"):
            pp = prev.predict("fire_core", X, k)
            rp = binary_report(y, pp, prev.threshold("fire_core", k), p_ref=clim)
            rp["top5pct"] = topk_report(rows["T"], y, pp, max(1, store.n_cells // 20))
            entry["prev_fire_core"] = rp
            del pp
        if inj is not None and k <= NWP_MAX_LEAD:
            Xn = store.make_X(rows["t0"], rows["cell"], rows["lead"], nwp=inject_nwp(store, rows["t0"], rows["cell"], rows["lead"], inj))
            pn = fc.predict("fire_nwp", Xn, k)
            tn = fc.thresholds_for("fire_nwp", k, regions)[rows["cell"]]
            r2 = binary_report(y, pn, tn, p_ref=clim)
            r2["top1pct"] = topk_report(rows["T"], y, pn, max(1, store.n_cells // 100))
            r2["event_3x3"] = event_3x3_report(rows["T"], rows["cell"], y, (pn >= tn).astype(np.float32), adj, store.n_cells)
            r2["note"] = "forecast weather = ERA5 truth + empirical Open-Meteo errors (simulated)"
            entry["v4_fire_nwp_sim"] = r2
            del Xn
        for b, s in baseline_scores(store, X, names).items():
            rb = binary_report(y, s, bthr[b], p_ref=clim if b != "climatology" else None)
            rb["top1pct"] = topk_report(rows["T"], y, s, max(1, store.n_cells // 100))
            entry[b] = rb
        lt = legacy_scores(store, rows, k)
        if lt is not None:
            m = ~np.isnan(lt)
            if m.sum() > 1000:
                rl = binary_report(y[m], lt[m], bthr.get("legacy_v3", 0.5))
                rl["coverage"] = round(float(m.mean()), 4)
                rl["v4_same_rows"] = binary_report(y[m], p[m], thr[m])
                entry["legacy_v3"] = rl
        res["leads"][int(k)] = entry
        _log(
            f"lead {k:>2}: v4 PR-AUC={rep['pr_auc']} F1={rep['f1']} BSS={rep.get('brier_skill_vs_clim')} | "
            f"clim PR-AUC={entry['climatology']['pr_auc']} nesterov={entry['nesterov_P']['pr_auc']} "
            f"({time.perf_counter()-tk:.0f}s)"
        )
        del X, rows, vrows
        gc.collect()

    # ---- rain outlook (predictability of weather itself)
    if fc.has("rain_core"):
        for k in leads:
            rows = store.full_grid_rows(TEST_START, store.dates[-1] - pd.Timedelta(days=1), k, target="rain")
            m = rows["cell"] % 7 == 0
            rows = {kk: v[m] for kk, v in rows.items()}
            X = store.make_X(rows["t0"], rows["cell"], rows["lead"])
            pr = fc.predict("rain_core", X, k)
            clim = X[:, names.index("T_clim_rain_dayfrac")]
            rr = binary_report(rows["y"], pr, fc.threshold("rain_core", k), p_ref=clim)
            rr["climatology_pr_auc"] = binary_report(rows["y"], clim, 0.5)["pr_auc"]
            res["rain"][int(k)] = rr
            _log(f"rain lead {k:>2}: PR-AUC={rr['pr_auc']} (clim {rr['climatology_pr_auc']}) BSS={rr['brier_skill_vs_clim']}")

    # ---- real archived forecasts check (fire_nwp) on the 16 sample cells
    try:
        res["nwp_real_check"] = nwp_real_forecast_check(store, fc)
    except Exception as exc:  # noqa: BLE001
        res["nwp_real_check"] = {"error": str(exc)[:300]}

    res["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    (out_dir / "evaluation_v4.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    write_markdown(res, out_dir / "EVALUATION_V4.md")
    plot_skill(res, out_dir / "skill_vs_lead.png")
    _log(f"done -> {out_dir}")
    return res


def nwp_real_forecast_check(store: FeatureStore, fc: Forecaster) -> dict | None:
    p = V4_INTERIM / "nwp" / "openmeteo_prevruns_valid_2025_2026.parquet"
    if not fc.has("fire_nwp") or not p.is_file():
        return None
    from vnfire.features.nwp_features import nwp_from_daily_forecast

    pr = pd.read_parquet(p)
    pr["date"] = pd.to_datetime(pr["date"])
    out = {}
    cells = sorted(pr["cell_idx"].unique())
    for k in range(1, NWP_MAX_LEAD + 1):
        Ys, Pc, Pn = [], [], []
        for c in cells:
            sub = pr[pr["cell_idx"] == c]
            piv = {v: sub.pivot_table(index="date", columns="lead", values=v) for v in ("t_max", "rh_min", "vpd13", "wind_max", "rain24")}
            Ts = piv["t_max"].index
            Ts = Ts[(Ts >= pd.Timestamp(TEST_START) + pd.Timedelta(days=k)) & (Ts <= store.dates[-1])]
            t_idx = np.array([store.date_index(d) for d in Ts])
            t_idx = t_idx[(t_idx < len(store.dates)) & store.label_valid[np.clip(t_idx, 0, len(store.dates) - 1)]]
            if len(t_idx) == 0:
                continue
            t0 = t_idx - k
            cell = np.full(len(t0), c)
            daily = {}
            for v in piv:
                arr = np.full((k, len(t0)), np.nan, dtype=np.float32)
                for j in range(1, k + 1):
                    dj = store.dates[t0 + j]
                    arr[j - 1] = piv[v].reindex(dj)[j].to_numpy(dtype=np.float32) if j in piv[v].columns else np.nan
                daily[v] = arr
            ok = np.all(np.isfinite(np.stack([daily[v] for v in daily])), axis=(0, 1))
            if ok.sum() == 0:
                continue
            daily = {v: a[:, ok] for v, a in daily.items()}
            t0, cell = t0[ok], cell[ok]
            nwp = nwp_from_daily_forecast(daily, store.F["dry_days"][t0, cell], k)
            Xc = store.make_X(t0, cell, np.full(len(t0), k))
            Xn = store.make_X(t0, cell, np.full(len(t0), k), nwp=nwp)
            Ys.append(store.labels(t0, cell, np.full(len(t0), k)))
            Pc.append(fc.predict("fire_core", Xc, k))
            Pn.append(fc.predict("fire_nwp", Xn, k))
        if not Ys:
            continue
        y = np.concatenate(Ys)
        pc, pn = np.concatenate(Pc), np.concatenate(Pn)
        out[k] = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "core": binary_report(y, pc, fc.threshold("fire_core", k)),
            "nwp_real_forecast": binary_report(y, pn, fc.threshold("fire_nwp", k)),
        }
    return out


def plot_skill(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = sorted(int(k) for k in res["leads"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    series = [("v4_fire_core", "v4 core", "#1f5fae"), ("v4_fire_nwp_sim", "v4 + NWP", "#0f9d58"),
              ("nesterov_P", "Nesterov P (Kiểm lâm)", "#d9480f"), ("fwi", "FWI", "#9c36b5"),
              ("persistence", "Quán tính", "#868e96"), ("climatology", "Khí hậu", "#adb5bd")]
    for key, lab, col in series:
        xs = [k for k in L if key in res["leads"][k] and res["leads"][k][key].get("pr_auc") is not None]
        if xs:
            ax[0].plot(xs, [res["leads"][k][key]["pr_auc"] for k in xs], marker="o", label=lab, color=col)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Tầm dự báo (ngày)")
    ax[0].set_ylabel("PR-AUC (test 2025–2026)")
    ax[0].set_title("Cháy rừng: kỹ năng theo tầm dự báo")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    if res.get("rain"):
        R = sorted(int(k) for k in res["rain"])
        ax[1].plot(R, [res["rain"][k]["brier_skill_vs_clim"] for k in R], marker="o", color="#1971c2", label="Mưa ≥1 mm")
        ax[1].plot(L, [res["leads"][k]["v4_fire_core"].get("brier_skill_vs_clim") for k in L], marker="s", color="#e8590c", label="Cháy rừng")
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].set_xscale("log")
        ax[1].set_xlabel("Tầm dự báo (ngày)")
        ax[1].set_ylabel("Brier skill score vs khí hậu")
        ax[1].set_title("Giới hạn dự báo: kỹ năng → 0 ở tầm xa")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _bold_best(vals: dict, exclude: tuple = ()) -> list[str]:
    nums = {k: v for k, v in vals.items() if isinstance(v, (int, float)) and k not in exclude}
    best = max(nums.values()) if nums else None
    return [f"**{v}**" if (k in nums and v == best) else str(v) for k, v in vals.items()]


def write_markdown(res: dict, path: Path) -> None:
    L = sorted(int(k) for k in res["leads"])
    lines = [
        "# ĐÁNH GIÁ MÔ HÌNH v4 TRÊN TẬP TEST ĐỘC LẬP",
        "",
        f"Tập test: **{res['test_period'][0]} → {res['test_period'][1]}** (giờ VN), mọi ô 0.10° × mọi ngày, phân bố tự nhiên, "
        "không cắt mẫu âm. Ngưỡng cảnh báo của mọi mô hình và baseline đều chọn trên năm 2024 (val), không chạm vào test.",
        "",
        "Nhãn: có ít nhất 1 điểm cháy VIIRS 375 m trên lớp phủ rừng trong ô vào ngày mục tiêu (một cảm biến mỗi ngày: S-NPP; NOAA-20/21 khi S-NPP không có dữ liệu, S-NPP dừng từ 02/11/2026). Ngày không vệ tinh nào có dữ liệu bị loại.",
        "",
        "## 1. Cháy rừng: PR-AUC theo tầm dự báo (càng cao càng tốt)",
        "",
        "In đậm = tốt nhất trong các mô hình **không dùng dự báo thời tiết** của dòng đó (cột NWP dùng thêm thông tin nên để riêng).",
        "",
        f"| Lead (ngày) | Tỷ lệ cháy | {res.get('release', 'v4')} core | Bản trước ({res.get('prev_release') or '—'}) | v4 + NWP (mô phỏng sai số) | Nesterov P | FWI | Quán tính | Khí hậu | Model v3 cũ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    g = lambda e, k: (e.get(k) or {}).get("pr_auc", "—") if isinstance(e.get(k), dict) else "—"  # noqa: E731
    cols1 = ["v4_fire_core", "prev_fire_core", "v4_fire_nwp_sim", "nesterov_P", "fwi", "persistence", "climatology", "legacy_v3"]
    for k in L:
        e = res["leads"][k]
        vals = {c: g(e, c) for c in cols1}
        lines.append(f"| {k} | {e['v4_fire_core']['base_rate']:.4f} | " + " | ".join(_bold_best(vals, exclude=("v4_fire_nwp_sim",))) + " |")
    lines += ["", "## 2. Vận hành: F1, Precision, Recall (ngưỡng chọn trên 2024) và Top-K", "",
              "| Lead | F1 | Precision | Recall | BSS vs khí hậu | Recall@Top1% ô/ngày | Recall@Top5% | F1 sự kiện 3x3 cùng ngày | Cảnh báo/ngày |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in L:
        r = res["leads"][k]["v4_fire_core"]
        lines.append(
            f"| {k} | {r['f1']} | {r['precision']} | {r['recall']} | {r.get('brier_skill_vs_clim')} | {r['top1pct']['recall']} | "
            f"{r['top5pct']['recall']} | {r['event_3x3']['f1_3x3']} | {r['event_3x3']['alerts_per_day']} |"
        )
    lines += ["", "## 3. So sánh F1 cùng giao thức với baseline", "",
              f"| Lead | {res.get('release', 'v4')} core | Bản trước ({res.get('prev_release') or '—'}) | v4+NWP | Nesterov P | FWI | Quán tính | Khí hậu | Model v3 cũ |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    f = lambda e, k: e[k]["f1"] if isinstance(e.get(k), dict) and "f1" in e[k] else "—"  # noqa: E731
    cols3 = ["v4_fire_core", "prev_fire_core", "v4_fire_nwp_sim", "nesterov_P", "fwi", "persistence", "climatology", "legacy_v3"]
    for k in L:
        e = res["leads"][k]
        vals = {c: f(e, c) for c in cols3}
        lines.append(f"| {k} | " + " | ".join(_bold_best(vals, exclude=("v4_fire_nwp_sim",))) + " |")
    if res.get("rain"):
        lines += ["", "## 4. Giới hạn dự báo thời tiết: mô hình 'ngày D có mưa ≥ 1 mm?'", "",
                  "| Lead | PR-AUC mô hình | PR-AUC khí hậu | Brier skill vs khí hậu |", "|---:|---:|---:|---:|"]
        for k in sorted(int(x) for x in res["rain"]):
            r = res["rain"][k]
            lines.append(f"| {k} | {r['pr_auc']} | {r['climatology_pr_auc']} | {r['brier_skill_vs_clim']} |")
        no_skill = [k for k in sorted(int(x) for x in res["rain"])
                    if (res["rain"][k].get("brier_skill_vs_clim") is not None and res["rain"][k]["brier_skill_vs_clim"] <= 0)]
        when = f"từ lead {no_skill[0]} ngày trở đi Brier skill ≤ 0" if no_skill else "Brier skill vẫn dương ở mọi lead đã đo"
        lines += ["", f"> Không có dự báo thời tiết số (NWP), {when}: trạng thái khí quyển tại as-of chỉ giúp được vài ngày. "
                  "Đứng ở 31/07 không thể biết chắc 01/10 có mưa. Ở tầm xa mô hình trả về xác suất khí hậu có điều chỉnh "
                  "theo ENSO và độ hạn tích lũy. Đây là giới hạn vật lý, không phải lỗi mô hình."]
    if res.get("nwp_real_check"):
        lines += ["", "## 5. Kiểm chứng với dự báo thời tiết THẬT (Open-Meteo lưu trữ, 16 ô mẫu)", "", "| Lead | n | Cháy | PR-AUC core | PR-AUC + NWP thật |", "|---:|---:|---:|---:|---:|"]
        for k, r in sorted(res["nwp_real_check"].items(), key=lambda x: int(x[0])) if isinstance(res["nwp_real_check"], dict) and "error" not in res["nwp_real_check"] else []:
            lines.append(f"| {k} | {r['n']} | {r['positives']} | {r['core']['pr_auc']} | {r['nwp_real_forecast']['pr_auc']} |")
    lines += ["", "![skill](skill_vs_lead.png)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    evaluate()
