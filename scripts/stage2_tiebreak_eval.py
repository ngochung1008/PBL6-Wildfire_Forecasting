"""D1/D2 bổ sung: v5.0 / v4.2 + NWP xếp hạng theo điểm THÔ (= xác suất phục vụ, phá hoà bằng chính mô hình).
Không có tham số nào được khớp: xác suất, ngưỡng, tập cảnh báo tại ngưỡng giữ nguyên; chỉ thứ tự trong cùng một bậc
isotonic thay đổi. Đầu vào: data/v4/diag/raw_nwp_lead1_{val2024,test}.parquet (scripts/stage2_raw_nwp.py).
Ghi: reports/v6/stage2/tiebreak_results.json, tiebreak_tables.md
Chạy:  PYTHONPATH=. python -X utf8 scripts/stage2_tiebreak_eval.py     (~8 phút)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_local_d012 as S  # noqa: E402
from vnfire.features.fwi import nesterov_class  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import REGION_NAMES, region_codes_of  # noqa: E402

K5 = round(S.N * 0.05)
g = load_grid()
reg = region_codes_of(g)
nb = S.nbr_table(g)
forest = g["is_forest_eligible"].to_numpy(dtype=bool)
nest = np.load(S.FEAT / "nesterov_log.npy", mmap_mode="r")


def load(split):
    days, d = S.load_val() if split == "val" else S.load_test()
    r = pd.read_parquet(S.DIAG / f"raw_nwp_lead1_{'val2024' if split == 'val' else 'test'}.parquet")
    _, rr = S.to2d(r["T"].to_numpy(), r["cell"].to_numpy(), {"raw_v50": r["raw_v50"].to_numpy(), "raw_v42": r["raw_v42"].to_numpy()})
    d.update(rr)
    return days, d


out = {}
ev = S.press_events(g)
for split in ("val", "test"):
    days, d = load(split)
    Y = d["y"]
    ranks, M = {}, {}
    for k, s in (("v50", d["v50"]), ("v50_raw", d["raw_v50"]), ("v42", d["v42"]), ("v42_raw", d["raw_v42"]),
                 ("X6", d["X6"])):
        M[k], ranks[k] = S.core_metrics(Y, s, None)
        print(split, k, round(M[k]["pr"], 4), flush=True)
    o = {"metrics": M, "boot": {}}
    for a, b in (("v50_raw", "v50"), ("X6", "v50_raw")):
        o["boot"][f"{a}-{b}"] = S.boot_delta(Y, d[{"v50_raw": "raw_v50"}.get(a, a)], d[{"v50_raw": "raw_v50"}.get(b, b)],
                                             ranks[a], ranks[b], reps=100)
        print(split, "boot", a, b, o["boot"][f"{a}-{b}"], flush=True)
    # theo vùng
    regm = np.broadcast_to(reg[None, :], Y.shape)
    o["region_top5"] = {}
    for k in ranks:
        h = (ranks[k] <= K5) & Y
        o["region_top5"][k] = {REGION_NAMES[r]: float(h[regm == r].sum() / max((Y & (regm == r)).sum(), 1)) for r in range(len(REGION_NAMES))}
    o["n_pos_region"] = {REGION_NAMES[r]: int((Y & (regm == r)).sum()) for r in range(len(REGION_NAMES))}
    # Kiểm lâm cùng diện tích
    cls = nesterov_class(np.expm1(np.asarray(nest[days - 1], dtype=np.float64)))
    o["kiemlam"] = {}
    for lvl, name in ((3, ">=III"), (4, ">=IV"), (5, "V")):
        kl = forest[None, :] & (cls >= lvl)
        kday = kl.sum(axis=1)
        a = S.prf(Y, kl)
        o["kiemlam"][name] = {"kl": {**a, "cells_day": float(kday.mean())}}
        for k in ("v50", "v50_raw"):
            b = S.prf(Y, ranks[k] <= kday[:, None])
            o["kiemlam"][name][k] = {**b, "need": int(np.ceil(np.quantile(ranks[k][Y], a["R"])))}
    # D0 ở ngân sách cố định
    E = S.Events(days, Y, nb)
    o["d0"] = {f"{k}@{K}": E.score(ranks[k] <= K) for k in ("v50", "v50_raw") for K in (52, 140)}
    # báo chí
    pt = S.press_table(ev, "val_2024" if split == "val" else "test_2025plus", days, {k: ranks[k] for k in ("v50", "v50_raw", "v42", "v42_raw")}, nb)
    o["press"] = S.press_summary(pt, ["v50", "v50_raw", "v42", "v42_raw"])
    out[split] = o

(S.OUT / "tiebreak_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# ── markdown ──
NM = {"v50": "v5.0 + NWP phục vụ (isotonic, có đồng hạng)", "v50_raw": "v5.0 + NWP phá hoà bằng điểm thô",
      "v42": "v4.2 + NWP phục vụ", "v42_raw": "v4.2 + NWP phá hoà bằng điểm thô", "X6": "X6_combo (thí nghiệm v6)"}
L = ["### Phá hoà xếp hạng bằng điểm thô (không khớp tham số nào; xác suất / ngưỡng / cảnh báo tại ngưỡng giữ nguyên)\n",
     "| mô hình | PR val | PR test | ROC test | R̄ test | top 5 % test | K=52 R test | K=140 R test | K=293 R test |",
     "|---|---|---|---|---|---|---|---|---|"]
for k in NM:
    v, t = out["val"]["metrics"][k], out["test"]["metrics"][k]
    L.append(f"| {NM[k]} | {v['pr']:.3f} | {t['pr']:.3f} | {t['roc']:.3f} | {t['rbar'] * 100:.1f} | {t['top5'] * 100:.1f} | "
             f"{t['K52']['R'] * 100:.1f} | {t['K140']['R'] * 100:.1f} | {t['K293']['R'] * 100:.1f} |")
L.append("\nCI 90 % (bootstrap khối 7 ngày, 100 lần):\n")
L.append("| so sánh | ΔPR val | ΔPR test | ΔR̄ val (điểm) | ΔR̄ test (điểm) |")
L.append("|---|---|---|---|---|")
for key in out["val"]["boot"]:
    a, b = key.split("-")
    row = [f"| {NM[a]} − {NM[b]}"]
    for s in ("val", "test"):
        dp = out[s]["metrics"][a]["pr"] - out[s]["metrics"][b]["pr"]
        ci = out[s]["boot"][key]["d_pr_ci90"]
        row.append(f"{dp:+.4f} [{ci[0]:+.4f}; {ci[1]:+.4f}]")
    for s in ("val", "test"):
        dr = (out[s]["metrics"][a]["rbar"] - out[s]["metrics"][b]["rbar"]) * 100
        ci = out[s]["boot"][key]["d_rbar_ci90"]
        row.append(f"{dr:+.2f} [{ci[0] * 100:+.2f}; {ci[1] * 100:+.2f}]")
    L.append(" | ".join(row) + " |")
L.append("\n**Top 5 % theo vùng (%)** — phá hoà so với phục vụ:\n")
regs = [r for r in REGION_NAMES]
L.append("| tập | mô hình | " + " | ".join(f"{r} (n={out['test']['n_pos_region'][r]} test)" for r in regs) + " |")
L.append("|---|---|" + "---|" * len(regs))
for s in ("val", "test"):
    for k in ("v50", "v50_raw", "X6"):
        rt = out[s]["region_top5"][k]
        base = out[s]["region_top5"]["v50"]
        L.append(f"| {s} | {NM[k]} | " + " | ".join(f"{rt[r] * 100:.1f}" + ("" if k == "v50" else f" ({(rt[r] - base[r]) * 100:+.1f})")
                                                   for r in regs) + " |")
L.append("\n**Kiểm lâm cùng diện tích (test)** — R / P (%), ô/ngày cần để bằng recall KL:\n")
L.append("| | " + " | ".join(out["test"]["kiemlam"]) + " |")
L.append("|---|" + "---|" * 3)
for k in ("kl", "v50", "v50_raw"):
    cells = []
    for lv, r in out["test"]["kiemlam"].items():
        x = r[k]
        cells.append(f"{x['R'] * 100:.1f} / {x['P'] * 100:.1f} · " + (f"{x['cells_day']:.0f} ô" if k == "kl" else f"cần {x['need']} ô"))
    L.append(f"| {'Kiểm lâm (mô phỏng)' if k == 'kl' else NM[k]} | " + " | ".join(cells) + " |")
L.append("\n**D0 ở ngân sách cố định (test)**: (a) F1 · (b) R vụ dung sai · (b) P dung sai\n")
L.append("| | K = 52 | K = 140 |")
L.append("|---|---|---|")
for k in ("v50", "v50_raw"):
    L.append(f"| {NM[k]} | " + " | ".join(
        f"{out['test']['d0'][f'{k}@{K}']['a_F1'] * 100:.1f} · {out['test']['d0'][f'{k}@{K}']['b_R_event_tol'] * 100:.1f} · "
        f"{out['test']['d0'][f'{k}@{K}']['b_P_alert_tol'] * 100:.1f}" for K in (52, 140)) + " |")
L.append("\n**Vụ báo chí (nhóm chính)** — trung vị phân vị 3×3 · top 5 % · top 10 %:\n")
L.append("| tập | n | " + " | ".join(NM[k] for k in ("v50", "v50_raw", "v42", "v42_raw")) + " |")
L.append("|---|---|" + "---|" * 4)
for s in ("val", "test"):
    p = out[s]["press"]["geo_ok (chính)"]
    L.append(f"| {s} | {p['n']} | " + " | ".join(f"{p[k + '_3']['median']:.1f} · {p[k + '_3']['top5']} · {p[k + '_3']['top10']}"
                                                for k in ("v50", "v50_raw", "v42", "v42_raw")) + " |")
(S.OUT / "tiebreak_tables.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
