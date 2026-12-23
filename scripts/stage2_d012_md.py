"""Dựng bảng markdown từ reports/v6/stage2/d012_results.json (đầu ra của stage2_local_d012.py). Không tính lại gì.
Chạy:  python -X utf8 scripts/stage2_d012_md.py   → reports/v6/stage2/d012_tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports/v6/stage2"
R = json.loads((D / "d012_results.json").read_text(encoding="utf-8"))
NAME = {"v42": "v4.2 + NWP", "v50": "v5.0 + NWP (đang phục vụ)", "X6": "X6_combo (thí nghiệm v6)",
        "S2": "S2 (stack LR, thí nghiệm)", "prob2": "trộn xác suất v4.2+v5.0", "logit2": "trộn logit v4.2+v5.0",
        "rank2": "trộn hạng v4.2+v5.0", "prob3": "trộn xác suất v4.2+v5.0+X6", "logit3": "trộn logit v4.2+v5.0+X6",
        "rank3": "trộn hạng v4.2+v5.0+X6"}


def pc(x, d=1):
    return "—" if x is None else f"{x * 100:.{d}f}"


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def w(t):
    return " / ".join(f"{v:.2f}" for v in t)


def nm(k):
    return NAME.get(k, k)


L: list[str] = []
add = L.append
win = R["winner"]
d2 = R["d2"]
sf = d2["_single_fold_pr"]

# ── D2 ──
add("### D2-a. Trọng số chọn trên val 2024 và kiểm tra ổn định (PR-AUC chặt, lead 1)\n")
add("Trọng số theo thứ tự (v4.2, v5.0, X6). \"Khớp chẵn → chấm lẻ\": chọn trọng số chỉ trên các tháng chẵn 2024 rồi chấm "
    "trên tháng lẻ (và ngược lại) — đây là con số val ngoài mẫu của chính quy trình chọn trọng số.\n")
add("| ứng viên | trọng số (toàn val) | PR val (trong mẫu chọn) | khớp chẵn → chấm lẻ | khớp lẻ → chấm chẵn | trọng số theo quý Q1 / Q2 / Q3 / Q4 |")
add("|---|---|---|---|---|---|")
for k in ("v42", "v50", "X6", "S2"):
    add(f"| {nm(k)} | — | {f3(R['val'][k]['pr'])} | {f3(sf[k][0])} | {f3(sf[k][1])} | — |")
for k in ("prob2", "logit2", "rank2", "prob3", "logit3", "rank3"):
    r = d2[k]
    fo = r["folds"]
    qs = "; ".join(f"Q{q['q']}: {w(q['w'])} (n={q['n_pos']})" for q in r["quarters"])
    add(f"| {nm(k)}{' **← chọn trên val**' if k == win else ''} | {w(r['w'])} | {f3(r['pr_val_in_sample'])} | "
        f"{f3(fo[0]['pr_oos'])} (w {w(fo[0]['w'])}) | {f3(fo[1]['pr_oos'])} (w {w(fo[1]['w'])}) | {qs} |")
add("\nGhi chú S2: điểm val của S2 là logit khớp chéo theo tháng chẵn/lẻ ngay từ v6 (đã ngoài mẫu); cột \"trong mẫu\" "
    "của S2 vì vậy cũng là ngoài mẫu.\n")

add("### D2-b. Trước – sau: val 2024 và test 2025+ (lead 1, có NWP)\n")
add("Brier val = isotonic khớp trên nửa năm kia (tháng chẵn ↔ lẻ) cho MỌI ứng viên. Brier test: v4.2 / v5.0 dùng "
    "hiệu chuẩn phát hành, các ứng viên khác dùng isotonic khớp trên toàn val 2024. R̄ = trung bình recall@top 1/2/5/10 %.\n")
add("| ứng viên | ROC val | PR val | Brier val | R̄ val | ROC test | PR test | Brier test | R̄ test | top 5 % test | top 10 % test |")
add("|---|---|---|---|---|---|---|---|---|---|---|")
for k in ("v42", "v50", "X6", "S2", "prob2", "rank2", "prob3", "rank3"):
    v, t = R["val"][k], R["test"][k]
    add(f"| {nm(k)}{' **(chọn trên val)**' if k == win else ''} | {f3(v['roc'])} | {f3(v['pr'])} | {v['brier']:.4f} | {pc(v['rbar'])} | "
        f"{f3(t['roc'])} | {f3(t['pr'])} | {t['brier']:.4f} | {pc(t['rbar'])} | {pc(t['top5'])} | {pc(t['top10'])} |")
add("")
add("Khoảng tin cậy 90 % (bootstrap khối 7 ngày, 200 lần) của chênh lệch người thắng trên val so với từng mô hình đơn:\n")
add("| so sánh | ΔPR-AUC val | ΔPR-AUC test | ΔR̄ val (điểm %) | ΔR̄ test (điểm %) |")
add("|---|---|---|---|---|")
for ref in ("v50", "v42"):
    bv, bt = R["boot"][f"{win}-{ref}|val"], R["boot"][f"{win}-{ref}|test"]
    dpv = R["val"][win]["pr"] - R["val"][ref]["pr"]
    dpt = R["test"][win]["pr"] - R["test"][ref]["pr"]
    drv = (R["val"][win]["rbar"] - R["val"][ref]["rbar"]) * 100
    drt = (R["test"][win]["rbar"] - R["test"][ref]["rbar"]) * 100
    add(f"| {nm(win)} − {nm(ref)} | {dpv:+.4f} [{bv['d_pr_ci90'][0]:+.4f}; {bv['d_pr_ci90'][1]:+.4f}] | "
        f"{dpt:+.4f} [{bt['d_pr_ci90'][0]:+.4f}; {bt['d_pr_ci90'][1]:+.4f}] | "
        f"{drv:+.2f} [{bv['d_rbar_ci90'][0] * 100:+.2f}; {bv['d_rbar_ci90'][1] * 100:+.2f}] | "
        f"{drt:+.2f} [{bt['d_rbar_ci90'][0] * 100:+.2f}; {bt['d_rbar_ci90'][1] * 100:+.2f}] |")
add("")

# ── D1 ──
add("### D1-a. Ngưỡng chọn trên val 2024 → áp nguyên lên test 2025+\n")
add("| ứng viên | điểm vận hành | ngưỡng | P / R / F1 val (trong mẫu chọn ngưỡng) | ô/ngày val | P / R / F1 test | Fβ test | ô/ngày test |")
add("|---|---|---|---|---|---|---|---|")
for k in ("v42", "v50", "S2", win, R["best_by_kind"]["rank"], "prob2"):
    for b in ("1", "1.5", "2"):
        v, t = R["val"][k][f"F{b}max"], R["test"][k][f"F{b}max"]
        add(f"| {nm(k)} | Max F{b} | {v['thr']:.4f} | {pc(v['P'])} / {pc(v['R'])} / {pc(v['F1'])} | {v['alerts_day']:.0f} | "
            f"{pc(t['P'])} / {pc(t['R'])} / {pc(t['F1'])} | F{b} = {pc(t['Fb'])} | {t['alerts_day']:.0f} |")
add("")
add("### D1-b. Ngân sách cố định K ô/ngày (top-K mỗi ngày, không có ngưỡng nào để chọn)\n")
add("K = 52 ≈ số ô cháy trung bình/ngày; 140 = 5 % lưới; 279 = 10 %; 293 = số ô VNFire cần để bắt bằng Kiểm lâm cấp III "
    "(theo compare_kiemlam.json); 750 ≈ diện tích Kiểm lâm cấp III/ngày. Ô: P / R / F1 (%).\n")
add("| ứng viên | tập | " + " | ".join(f"K = {K}" for K in (52, 140, 279, 293, 750)) + " |")
add("|---|---|" + "---|" * 5)
for k in ("v42", "v50", "S2", win, R["best_by_kind"]["rank"], "prob2"):
    for s in ("val", "test"):
        m = R[s][k]
        add(f"| {nm(k)} | {s} | " + " | ".join(f"{pc(m[f'K{K}']['P'])} / {pc(m[f'K{K}']['R'])} / {pc(m[f'K{K}']['F1'])}"
                                            for K in (52, 140, 279, 293, 750)) + " |")
add("")
add("### D1-c. So với Kiểm lâm (Nesterov mô phỏng) — cùng lưới, cùng ngày, cùng nhãn, cùng số ô cảnh báo mỗi ngày\n")
for s in ("val", "test"):
    kl = R["kiemlam"][s]
    add(f"**{s}** — Kiểm lâm: ≥ III {kl['>=III']['kl']['cells_day']:.0f} ô/ngày, ≥ IV {kl['>=IV']['kl']['cells_day']:.0f}, "
        f"V {kl['V']['kl']['cells_day']:.0f}.\n")
    keys = [k for k in kl[">=III"] if k != "kl"]
    add("| hệ thống | " + " | ".join(f"{lv}: R / P (%) | ô/ngày cần để bằng recall KL" for lv in kl) + " |")
    add("|---|" + "---|---|" * len(kl))
    add("| Kiểm lâm (mô phỏng) | " + " | ".join(f"{pc(kl[lv]['kl']['R'])} / {pc(kl[lv]['kl']['P'])} | {kl[lv]['kl']['cells_day']:.0f}"
                                               for lv in kl) + " |")
    for k in keys:
        add(f"| {nm(k)} | " + " | ".join(f"{pc(kl[lv][k]['R'])} / {pc(kl[lv][k]['P'])} | {kl[lv][k]['need_cells_day_for_kl_recall']}"
                                         for lv in kl) + " |")
    add("")

# ── D0 ──
add("### D0. Chấm song song: (a) chuẩn gốc ô-ngày chặt và (b) dung sai 3×3 ô / ±1 ngày cấp vụ cháy\n")
for s in ("val", "test"):
    d = R["d0"][s]
    e = d["_events"]
    add(f"**{s}** — {e['n_pos_celldays']} ô-ngày cháy gộp thành **{e['n_events']} vụ**; trung vị {e['median_celldays']:.0f} ô-ngày/vụ, "
        f"{pc(e['share_single_cellday'])} % vụ chỉ 1 ô-ngày, {pc(e['share_one_day'])} % vụ chỉ trong 1 ngày, p90 = {e['p90_celldays']:.0f}, "
        f"lớn nhất {e['max_celldays']}; {e['n_size>=3']} vụ ≥ 3 ô-ngày, {e['n_size>=10']} vụ ≥ 10 ô-ngày, {e['n_days>=2']} vụ kéo dài ≥ 2 ngày. Vùng \"được tính đúng\" của (b) chiếm {pc(e['share_tol_area'])} % ô-ngày → đó cũng là "
        f"precision (b) kỳ vọng của cảnh báo ngẫu nhiên.\n")
    add("| bộ cảnh báo | ô/ngày | (a) P | (a) R ô-ngày | (a) F1 | R vụ (khớp đúng ô-ngày) | (b) R ô-ngày dung sai | (b) R vụ dung sai | (b) R vụ — ngày đầu | (b) R vụ ≥ 3 ô-ngày | (b) R vụ ≥ 10 ô-ngày | (b) R vụ ≥ 2 ngày | (b) P dung sai | (b) F1 dung sai |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, o in d.items():
        if k.startswith("_"):
            continue
        base, _, op = k.partition("@")
        label = (nm(base) + (f" @ {op}" if op else "")).replace("@ thrF1", "@ ngưỡng Max F1 (val)")
        add(f"| {label} | {o['alerts_day']:.0f} | {pc(o['a_P_celld'])} | {pc(o['a_R_celld'])} | {pc(o['a_F1'])} | {pc(o['b_R_event_exact'])} | "
            f"{pc(o['b_R_celld_tol'])} | {pc(o['b_R_event_tol'])} | {pc(o['b_R_event_start_tol'])} | {pc(o['b_R_event_tol_size>=3'])} | {pc(o['b_R_event_tol_size>=10'])} | {pc(o['b_R_event_tol_days>=2'])} | {pc(o['b_P_alert_tol'])} | {pc(o['b_F1_tol'])} |")
    add("")

# ── báo chí ──
add("### Vụ cháy báo chí — phân vị hạng của ô vụ cháy trong ngày cháy (lead 1, có NWP; 0 % = rủi ro nhất cả nước)\n")
add("Cột \"ô\" = phân vị của đúng ô 0,1°; \"3×3\" = phân vị tốt nhất trong 3×3 ô quanh vụ. Ô: trung vị % · số vụ trong top 5 % · top 10 %.\n")
cols = R["press_cols"]
add("| tập | nhóm | n | " + " | ".join(f"{nm(k)} ô | {nm(k)} 3×3" for k in cols) + " |")
add("|---|---|---|" + "---|---|" * len(cols))
for s in ("val_2024", "test_2025plus"):
    for sub, o in R["press"][s].items():
        cells = []
        for k in cols:
            for suf in ("", "_3"):
                x = o[k + suf]
                cells.append("—" if x["median"] is None else f"{x['median']:.1f} · {x['top5']} · {x['top10']}")
        add(f"| {s} | {sub} | {o['n']} | " + " | ".join(cells) + " |")
add("")
(D / "d012_tables.md").write_text("\n".join(L), encoding="utf-8")
print("wrote", D / "d012_tables.md")
