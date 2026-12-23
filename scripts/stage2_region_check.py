"""D2 bổ sung: kiểm tra theo vùng + cháy mới cho các ứng viên trộn (dùng lại trọng số đã chốt trên val trong
reports/v6/stage2/d012_results.json — không chọn lại gì). Cùng tiêu chí 2, 3, 5 của RELEASE_V6.md:
Tây Nguyên top 5 % ≥ mốc; cháy mới top 5 % ≥ mốc + 1 điểm; không vùng nào tụt > 2 điểm top 5 %.
Mốc ở đây là v5.0 + NWP (bản đang phục vụ). CI 90 % = bootstrap khối 7 ngày (200 lần) cho Δtop5 theo vùng.
Chạy:  PYTHONPATH=. python -X utf8 scripts/stage2_region_check.py      (~2 phút)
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
from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import REGION_NAMES, region_codes_of  # noqa: E402

K5 = round(S.N * 0.05)
res = json.loads((S.OUT / "d012_results.json").read_text(encoding="utf-8"))
reg = region_codes_of(load_grid())
days_v, dv = S.load_val()
days_t, dt = S.load_test()
ong_v = pd.read_parquet(S.DIAG / "val_lead1_2024_v6.parquet", columns=["T", "cell", "ongoing"])
ong_t = pd.read_parquet(S.DIAG / "test_lead1_nwp_2025-01-01_2026-12-10_release.parquet", columns=["T", "cell", "ongoing"])
_, ov = S.to2d(ong_v["T"].to_numpy(), ong_v["cell"].to_numpy(), {"o": ong_v["ongoing"].to_numpy().astype(bool)})
_, ot = S.to2d(ong_t["T"].to_numpy(), ong_t["cell"].to_numpy(), {"o": ong_t["ongoing"].to_numpy().astype(bool)})
TR = S.transforms(dv, dt)
cands = {"v42": (dv["v42"], dt["v42"]), "v50": (dv["v50"], dt["v50"]), "X6": (dv["X6"], dt["X6"]), "S2": (dv["S2"], dt["S2"])}
for k in ("prob2", "rank2", "prob3", "rank3"):
    Zv, Zt = TR[k.rstrip("23")]
    cands[k] = (S.mix(Zv, res["d2"][k]["w"]), S.mix(Zt, res["d2"][k]["w"]))

out = {}
rng = np.random.default_rng(0)
for split, i, Y, O in (("val", 0, dv["y"], ov["o"]), ("test", 1, dt["y"], ot["o"])):
    regm = np.broadcast_to(reg[None, :], Y.shape)
    hit = {k: (S.day_rank(v[i]) <= K5) & Y for k, v in cands.items()}
    nd = Y.shape[0]
    # số trúng top 5 % theo (ngày, vùng) để bootstrap nhanh
    per_day = {k: np.stack([(h & (regm == r)).sum(axis=1) for r in range(len(REGION_NAMES))], 1) for k, h in hit.items()}
    pos_day = np.stack([(Y & (regm == r)).sum(axis=1) for r in range(len(REGION_NAMES))], 1)
    new = Y & ~O
    o = {"n_pos": {REGION_NAMES[r]: int(pos_day[:, r].sum()) for r in range(len(REGION_NAMES))}, "cand": {}}
    nb = int(np.ceil(nd / 7))
    idxs = [(rng.integers(0, nd - 6, size=nb)[:, None] + np.arange(7)).ravel()[:nd] for _ in range(200)]
    for k in cands:
        top5 = per_day[k].sum(0) / np.maximum(pos_day.sum(0), 1)
        d = {"top5_all": float(hit[k].sum() / Y.sum()), "top5_new": float((hit[k] & new).sum() / new.sum()),
             "region_top5": {REGION_NAMES[r]: float(top5[r]) for r in range(len(REGION_NAMES))}}
        if k != "v50":
            diff = [((per_day[k][ix].sum(0) - per_day["v50"][ix].sum(0)) / np.maximum(pos_day[ix].sum(0), 1)) for ix in idxs]
            diff = np.stack(diff)
            d["region_d_vs_v50_ci90"] = {REGION_NAMES[r]: [float(np.quantile(diff[:, r], 0.05)), float(np.quantile(diff[:, r], 0.95))]
                                         for r in range(len(REGION_NAMES))}
        o["cand"][k] = d
    out[split] = o
    print(split, "done", flush=True)

(S.OUT / "d2_region_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

# bảng markdown
L = ["### D2-c. Theo vùng và cháy mới — top 5 % recall (%), Δ so với v5.0 + NWP [CI 90 %]\n",
     "Tiêu chí (như RELEASE_V6): Tây Nguyên ≥ mốc; cháy mới ≥ mốc + 1 điểm; không vùng nào tụt > 2 điểm.\n"]
for split in ("val", "test"):
    o = out[split]
    regs = [r for r in REGION_NAMES if o["n_pos"][r] > 0]
    L.append(f"**{split}** — n ô-ngày cháy: " + ", ".join(f"{r} {o['n_pos'][r]}" for r in regs) + "\n")
    L.append("| ứng viên | tất cả | cháy mới | " + " | ".join(regs) + " | vùng tụt > 2 điểm |")
    L.append("|---|---|---|" + "---|" * len(regs) + "---|")
    base = o["cand"]["v50"]
    for k, d in o["cand"].items():
        cells, worst = [], []
        for r in regs:
            v = d["region_top5"][r] * 100
            if k == "v50":
                cells.append(f"{v:.1f}")
            else:
                dd = v - base["region_top5"][r] * 100
                lo, hi = (x * 100 for x in d["region_d_vs_v50_ci90"][r])
                cells.append(f"{v:.1f} ({dd:+.1f} [{lo:+.1f}; {hi:+.1f}])")
                if dd < -2:
                    worst.append(f"{r} {dd:+.1f}")
        dn = (d["top5_new"] - base["top5_new"]) * 100
        L.append(f"| {S.__dict__.get('NAME', {}).get(k, k)} | {d['top5_all'] * 100:.1f} | {d['top5_new'] * 100:.1f}"
                 + ("" if k == "v50" else f" ({dn:+.1f})") + " | " + " | ".join(cells) + " | "
                 + ("—" if k == "v50" else (", ".join(worst) or "không")) + " |")
    L.append("")
(S.OUT / "d2_region_tables.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
