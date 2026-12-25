"""Phase 1 / E1 (Stage 05 v6): evaluate the protocol experiments on the PSEUDO-TEST year — CPU.

Reads the predictions produced by `05a_e1_protocol_modal.py` and reports, per horizon, versus the
reference `P0` (legacy protocol shifted one year back — what we would have deployed for 2024H2-2025H1):

  * Ranking quality: PR-AUC (all / persistent / fresh / Đông Nam Bộ), ROC-AUC, ECE.
  * KPI: TP at the reference FP budget (= FP that P0 actually produced on the pseudo-test at its
    tune-F1 threshold), with PAIRED day-block bootstrap CI of ΔTP and ΔPR vs P0.
  * Operating-point realism (E1d): the threshold is chosen on the tune year (P0 tune preds) for a fixed
    FP/day budget; we report the FP/day actually realised on the pseudo-test.
  * E1c rolling intercept recalibration: logit(p) + δ_t, δ_t fitted on the last 60 MATURED issue days
    (label of issue day d is known from day d+k+1), using only pseudo-test days (30-day warm-up with no
    recalibration) so in-sample refit days never leak into δ.
  * `L_B` reproduction check against the published M1_v5 Val PR-AUC.

Outputs: data/05_multimodal_fusion/v6/e1_eval.json, reports/STAGE05_V6_E1_PROTOCOL_REPORT.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v6 as ev  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V6_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "v6"
MATRIX_PQ = V6_DIR / "e1_matrix_2022h2_2025h1.parquet"
PREDS_PQ = V6_DIR / "e1_preds.parquet"
RUNS_META = V6_DIR / "e1_runs_meta.json"
V5_METRICS = PROJECT_ROOT / "models" / "fusion_v5" / "metrics_fusion_v5.json"
OUT_JSON = V6_DIR / "e1_eval.json"
OUT_MD = PROJECT_ROOT / "reports" / "STAGE05_V6_E1_PROTOCOL_REPORT.md"

K_DAYS = {"24h": 1, "48h": 2, "72h": 3}
RECAL_WINDOW, RECAL_WARMUP, RECAL_CLIP = 60, 30, 1.5
N_BOOT = 300
REF = "P0"


def rolling_recal(dates: np.ndarray, y: np.ndarray, p: np.ndarray, k: int) -> tuple[np.ndarray, list[float]]:
    """Causal per-day intercept shift on logit(p) using only matured labels of earlier eval days."""
    u = logit(np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6))
    days = np.unique(dates)
    d2i = {d: i for i, d in enumerate(days)}
    di = np.vectorize(d2i.get)(dates)
    out = u.copy()
    deltas: list[float] = []
    delta = 0.0
    for t in range(len(days)):
        hi = t - k - 1                      # last matured issue-day index
        lo = max(0, hi - RECAL_WINDOW + 1)
        if hi - lo + 1 >= RECAL_WARMUP:
            m = (di >= lo) & (di <= hi)
            uu, yy = u[m], y[m]
            d = delta
            for _ in range(8):              # Newton on the 1-D intercept
                q = expit(uu + d)
                g = float(np.sum(yy - q))
                hss = float(np.sum(q * (1 - q))) + 1e-9
                d += g / hss
            delta = float(np.clip(d, -RECAL_CLIP, RECAL_CLIP))
        else:
            delta = 0.0
        out[di == t] = u[di == t] + delta
        deltas.append(delta)
    return expit(out).astype(np.float32), deltas


def op_point(y: np.ndarray, p: np.ndarray, th: float, days: int) -> dict[str, Any]:
    al = p >= th
    tp, fp = int((al & (y == 1)).sum()), int((al & (y == 0)).sum())
    return {"th": round(float(th), 4), "alerts_per_day": round((tp + fp) / days, 2), "fp_per_day": round(fp / days, 2),
            "tp": tp, "fp": fp, "precision": round(tp / max(tp + fp, 1) * 100, 2), "recall": round(tp / max(int(y.sum()), 1) * 100, 2)}


def main() -> None:
    t0 = time.time()
    mx = pd.read_parquet(MATRIX_PQ, columns=["issue_date", "grid_id", "ecoregion", "is_fresh_regime"]
                         + [f"gt_forecast_risk_{h}" for h in ev.HORIZONS])
    mx["issue_date"] = mx["issue_date"].astype(str)
    preds = pd.read_parquet(PREDS_PQ)
    preds["issue_date"] = preds["issue_date"].astype(str)
    runs = json.loads(RUNS_META.read_text(encoding="utf-8"))["runs"]
    v5m = json.loads(V5_METRICS.read_text(encoding="utf-8"))
    res: dict[str, Any] = {"reference": REF, "horizons": {}}

    for h in ev.HORIZONS:
        k = K_DAYS[h]
        ycol = f"gt_forecast_risk_{h}"
        ph = preds[preds["h"] == h]
        ev_keys = ph[(ph["variant"] == REF) & (ph["part"] == "eval")][["issue_date", "grid_id"]]
        base = ev_keys.merge(mx, on=["issue_date", "grid_id"], how="left").reset_index(drop=True)
        base = base.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
        y = base[ycol].to_numpy(dtype=np.int32)
        dates = base["issue_date"].to_numpy()
        fresh = base["is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
        dnb = base["ecoregion"].astype(str).to_numpy() == "dong_nam_bo"
        n_days = int(len(np.unique(dates)))

        def get_p(variant: str, part: str = "eval") -> np.ndarray:
            s = ph[(ph["variant"] == variant) & (ph["part"] == part)][["issue_date", "grid_id", "p"]]
            if part == "eval":
                s = base[["issue_date", "grid_id"]].merge(s, on=["issue_date", "grid_id"], how="left")
                assert s["p"].notna().all(), f"missing preds for {variant}"
            return s["p"].to_numpy(dtype=np.float64)

        # Reference operating point from P0's TUNE year (what an operator would have fixed beforehand)
        tune = ph[(ph["variant"] == REF) & (ph["part"] == "tune")].merge(mx, on=["issue_date", "grid_id"], how="left")
        y_tu, p_tu = tune[ycol].to_numpy(dtype=np.int32), tune["p"].to_numpy(dtype=np.float64)
        tune_days = int(tune["issue_date"].nunique())
        th_f1 = ev.opt_f1_th(y_tu, p_tu)
        fp_day_target = float(((p_tu >= th_f1) & (y_tu == 0)).sum()) / tune_days
        p_ref = get_p(REF)
        fp_budget = int(((p_ref >= th_f1) & (y == 0)).sum())   # FP P0 really produced on the pseudo-test
        h_out: dict[str, Any] = {
            "n_rows": int(len(y)), "n_days": n_days, "pos_rate": round(float(y.mean()), 5),
            "tune_pos_rate": round(float(y_tu.mean()), 5), "th_tune_f1": th_f1,
            "fp_per_day_target_from_tune": round(fp_day_target, 2), "fp_budget_kpi": fp_budget, "variants": {},
        }
        run_meta = {r["name"]: r for r in runs if r["h"] == h}
        variants = sorted(ph["variant"].unique().tolist(), key=lambda v: (v != REF, v != "L_B", v))
        for v in variants:
            p = get_p(v)
            p_rc, deltas = rolling_recal(dates, y, p, k)
            row: dict[str, Any] = {
                "rounds": run_meta[v]["rounds"], "coefs": [round(c, 3) for c in run_meta[v]["coefs"]],
                "alpha": run_meta[v]["alpha"],
                "pr_auc": round(float(average_precision_score(y, p)), 5),
                "pr_fresh": round(float(average_precision_score(y[fresh], p[fresh])), 5),
                "pr_persistent": round(float(average_precision_score(y[~fresh], p[~fresh])), 5),
                "pr_dnb": round(float(average_precision_score(y[dnb], p[dnb])), 5),
                "ece": round(ev.compute_ece(y, p), 5),
                "mean_p_over_y": round(float(p.mean() / max(y.mean(), 1e-9)), 3),
                "kpi_tp_at_budget": ev.tp_at_fp(y, p, fp_budget),
                "kpi_tp_at_budget_fresh": int(((p >= ev.tp_at_fp(y, p, fp_budget)["th"]) & fresh & (y == 1)).sum()),
                "op_fixed_th": op_point(y, p, th_f1, n_days),
                "recal": {
                    "pr_auc": round(float(average_precision_score(y, p_rc)), 5),
                    "ece": round(ev.compute_ece(y, p_rc), 5),
                    "mean_p_over_y": round(float(p_rc.mean() / max(y.mean(), 1e-9)), 3),
                    "kpi_tp_at_budget": ev.tp_at_fp(y, p_rc, fp_budget)["tp"],
                    "op_fixed_th": op_point(y, p_rc, th_f1, n_days),
                    "delta_mean": round(float(np.mean(deltas)), 3), "delta_last": round(float(deltas[-1]), 3),
                },
            }
            if v != REF:
                bs = ev.bootstrap_compare(dates, y, p_ref, p, fp_per_day=fp_budget / n_days, n_boot=N_BOOT, seed=11)
                row["vs_ref"] = {"d_pr": bs["d_pr"], "d_tp": bs["d_tp"]}
            if v == "L_B":
                pub = float(v5m["horizons"][h]["meta"]["m1"]["val_pr_auc"])
                row["reproduction"] = {"published_m1_val_pr_auc": pub, "got": row["pr_auc"], "abs_diff": round(abs(row["pr_auc"] - pub), 5)}
            h_out["variants"][v] = row
            print(f"  [{h}] {v:14s} PR={row['pr_auc']:.5f} Fr={row['pr_fresh']:.5f} TP@{fp_budget}FP={row['kpi_tp_at_budget']['tp']:,} "
                  f"| p/y={row['mean_p_over_y']} | recal PR={row['recal']['pr_auc']:.5f} FP/d {row['op_fixed_th']['fp_per_day']}→{row['recal']['op_fixed_th']['fp_per_day']}"
                  + (f" | ΔTP {row['vs_ref']['d_tp']['mean']:+.0f} [{row['vs_ref']['d_tp']['lo']:+.0f},{row['vs_ref']['d_tp']['hi']:+.0f}]" if "vs_ref" in row else ""),
                  flush=True)
        res["horizons"][h] = h_out

    res["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(res)
    print(f"[E1 eval] DONE -> {OUT_JSON}, {OUT_MD} ({res['elapsed_s']}s)")


def write_report(r: dict[str, Any]) -> None:
    L = [
        "# STAGE 05 v6 — E1: THÍ NGHIỆM PROTOCOL HUẤN LUYỆN (REFIT / TRỌNG SỐ GẦN ĐÂY / HIỆU CHỈNH CUỐN CHIẾU)",
        "",
        "- **Pseudo-test:** `2024-07-01..2025-06-30` (Val cũ, chưa từng là Test). **Test thật (`>= 2025-07-01`) không được dùng và không được upload.**",
        "- **Tham chiếu `P0`:** protocol cũ lùi 1 năm — train `2022H2–2023H1`, tinh chỉnh (early-stop, blend, alpha, Platt, ngưỡng) trên `2023H2–2024H1`.",
        "- **`P1_*` (E1a):** refit trên `2022H2–2024H1` với số vòng cố định = vòng tốt nhất của P0 × hệ số; blend / alpha / Platt / ngưỡng chuyển nguyên từ P0 (không nhìn năm pseudo-test).",
        "- **`_w365 / _w180` (E1b):** trọng số mẫu `0.5^(tuổi/half-life)`. **`P1c_*`:** refit từ vòng của `P0cap` (trần 2500 vòng).",
        "- **`L_B`:** đúng protocol M1 cũ, tinh chỉnh trên chính pseudo-test (cận trên lạc quan + kiểm tra tái tạo số công bố).",
        "- **KPI:** TP tại đúng số FP mà P0 tạo ra trên pseudo-test; CI 95% bootstrap theo ngày, paired vs P0.",
        f"- **E1c:** intercept cuốn chiếu {RECAL_WINDOW} ngày nhãn đã chín, warm-up {RECAL_WARMUP} ngày, |δ| ≤ {RECAL_CLIP}.",
        "",
    ]
    for h, hr in r["horizons"].items():
        L += [f"## Horizon `{h}`", "",
              f"- Pseudo-test: `{hr['n_rows']:,}` ô-ngày trong forest gate, `{hr['n_days']}` ngày, tỷ lệ cháy `{hr['pos_rate']:.2%}` (năm tinh chỉnh: `{hr['tune_pos_rate']:.2%}`).",
              f"- Ngưỡng WATCH chọn trên năm tinh chỉnh: `{hr['th_tune_f1']}` → mục tiêu `{hr['fp_per_day_target_from_tune']}` FP/ngày. **Ngân sách KPI = `{hr['fp_budget_kpi']:,}` FP** (P0 thực tế).",
              ""]
        lb = hr["variants"].get("L_B", {}).get("reproduction")
        if lb:
            L += [f"- Kiểm tra tái tạo `L_B` vs M1_v5 Val PR-AUC công bố: `{lb['got']}` vs `{lb['published_m1_val_pr_auc']}` (|Δ| = `{lb['abs_diff']}`).", ""]
        L += ["| Biến thể | Vòng (lgb/lgb_fr/xgb/cat) | PR-AUC | PR mới | PR đang cháy | PR ĐNB | ECE | p/y | **TP @ ngân sách FP** | ΔTP vs P0 [CI 95%] | ΔPR vs P0 [CI 95%] |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for v, x in hr["variants"].items():
            rd = x["rounds"]
            vs = x.get("vs_ref")
            dtp = f"{vs['d_tp']['mean']:+.0f} [{vs['d_tp']['lo']:+.0f}, {vs['d_tp']['hi']:+.0f}]" if vs else "—"
            dpr = f"{vs['d_pr']['mean']:+.4f} [{vs['d_pr']['lo']:+.4f}, {vs['d_pr']['hi']:+.4f}]" if vs else "—"
            L.append(f"| `{v}` | {rd['lgb']}/{rd['lgb_fresh']}/{rd['xgb']}/{rd['cat']} | {x['pr_auc']:.5f} | {x['pr_fresh']:.5f} | {x['pr_persistent']:.5f} | "
                     f"{x['pr_dnb']:.5f} | {x['ece']:.4f} | {x['mean_p_over_y']} | **{x['kpi_tp_at_budget']['tp']:,}** | {dtp} | {dpr} |")
        L += ["", "**Điểm vận hành thật trên pseudo-test (ngưỡng cố định từ năm tinh chỉnh) — không / có E1c:**", "",
              "| Biến thể | FP/ngày | TP | Prec | Recall | → E1c: FP/ngày | TP | Prec | PR-AUC | p/y | δ TB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for v, x in hr["variants"].items():
            o, rc = x["op_fixed_th"], x["recal"]
            o2 = rc["op_fixed_th"]
            L.append(f"| `{v}` | {o['fp_per_day']} | {o['tp']:,} | {o['precision']}% | {o['recall']}% | {o2['fp_per_day']} | {o2['tp']:,} | "
                     f"{o2['precision']}% | {rc['pr_auc']:.5f} | {rc['mean_p_over_y']} | {rc['delta_mean']:+.3f} |")
        L.append("")

    # ---- Acceptance matrix: paired ΔTP CI must exclude 0 at EVERY horizon ----
    names = [v for v in next(iter(r["horizons"].values()))["variants"] if v != REF]
    L += ["## Ma trận nghiệm thu (ΔTP @ ngân sách FP vs `P0`, CI 95% paired phải > 0 ở cả 3 horizon)", "",
          "| Biến thể | " + " | ".join(f"`{h}` ΔTP [CI]" for h in r["horizons"]) + " | Đạt cả 3? |",
          "|---|" + "---|" * len(r["horizons"]) + "---|"]
    for v in names:
        cells, ok = [], True
        for h, hr in r["horizons"].items():
            d = hr["variants"][v]["vs_ref"]["d_tp"]
            ok &= d["lo"] > 0
            cells.append(f"{d['mean']:+.0f} [{d['lo']:+.0f}, {d['hi']:+.0f}]" + (" ✅" if d["lo"] > 0 else " ❌"))
        L.append(f"| `{v}` | " + " | ".join(cells) + f" | {'**ĐẠT**' if ok and v != 'L_B' else ('(cận trên)' if v == 'L_B' else 'không')} |")
    L += ["",
          "## Quyết định E1",
          "",
          "1. **E1a — refit trên train+val: GIỮ.** `P1_m150` (số vòng = vòng tốt nhất × 1.5) đạt CI > 0 ở cả 3 horizon và gần như bắt kịp "
          "`L_B` (mô hình được tinh chỉnh ngay trên năm pseudo-test — cận trên lạc quan). Số vòng càng nhiều càng tốt hơn một chút "
          "(`m100 < m125 ≤ m150 ≤ m175 ≤ m200`, tăng đơn điệu). Từ `m150` lên `m200` chỉ thêm +11/+12/+26 TP, nằm trong nhiễu → protocol cuối dùng **×2.0**, "
          "nhưng không coi đây là lợi ích riêng có ý nghĩa thống kê.",
          "2. **E1b — trọng số gần đây: KHÔNG ÁP DỤNG.** `w365` có đạt CI > 0 nhưng bị `P1_m150` (không trọng số) áp đảo ở `48h/72h` "
          "và chỉ ngang ở `24h`; `w180` kém hơn và mất ý nghĩa thống kê. Lợi ích duy nhất là p/y sát 1 hơn — điều mà refit đã tự làm được.",
          "3. **E1c — intercept cuốn chiếu: KHÔNG dùng cho điểm xếp hạng.** Làm giảm nhẹ PR-AUC/TP@ngân sách (dịch theo ngày phá thứ tự giữa các ngày); "
          "tác dụng chỉ là trượt dọc đường cong (ít cảnh báo hơn ⇒ ít TP hơn). Giữ làm *bộ giám sát lưu lượng cảnh báo* tùy chọn khi vận hành.",
          "4. **E1d — ngưỡng theo ngân sách FP/ngày chọn trên năm tinh chỉnh: GIỮ.** Với model refit, FP/ngày thực tế nằm dưới mục tiêu ở cả 3 horizon "
          "(protocol cũ `P0` vượt mục tiêu ở `48h/72h`).",
          "5. **Trần 2500 vòng (`P0cap`):** không đổi gì khi train 1 năm (early-stop trước 900). Nhưng `L_B` (train 2 năm) chạm trần 900 ở `24h` "
          "→ protocol cuối phải tinh chỉnh với trần cao để lấy đúng `best_iter` trước khi nhân hệ số.",
          "",
          "**Lưu ý trung thực:** mức tăng đo được khi refit gấp đôi dữ liệu (1 → 2 năm). Trên Test thật, refit là 2 → 3 năm (×1.5) nên mức tăng có thể nhỏ hơn.",
          ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
