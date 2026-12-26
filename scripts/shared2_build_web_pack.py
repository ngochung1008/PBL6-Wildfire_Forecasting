"""Đóng gói dự đoán 79 ngày sạch (23/09 -> 10/12/2026) của v5U, X5s và v5.0 + NWP cho web.

    python -X utf8 scripts/shared2_build_web_pack.py [--src D:/Project/compare_shared2_out]

CHỈ ĐỌC thư mục nguồn; ghi hai file vào reports/shared2/:
- predictions_79d.npz : mỗi ngày xếp ô từ rủi ro cao xuống thấp (order) kèm xác suất đã hiệu chuẩn (p_sorted, uint16,
  đơn vị 1e-4), số ô vượt ngưỡng (n_alert) và nhãn L0/LU theo ngày (đóng gói bit).
- summary.json        : các bảng đã kiểm chứng của COMPARE_SHARED2.md và UNION_STUDY.md, ngưỡng, nguồn, giới hạn.

Không chọn mô hình, không khớp lại gì. Cách tính lấy nguyên từ _union_study/scripts/union_study.py. Trước khi ghi, script
đối chiếu (1) precision/recall tính lại từ gói với res_<khung>.json, (2) PR-AUC với compare_data.json, (3) từng dòng bảng
với hai file .md; lệch là dừng.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.grid import load_grid  # noqa: E402

N = 2793
P_SCALE = 10_000
WINDOWS = {"24h": 1, "48h": 2, "72h": 3}
MODELS = ("v5U", "X5s", "v50")
LABELS = ("L0", "LU")
SNPP_LOST = "2026-11-03"
OUT = ROOT / "reports" / "shared2"
DIAG = ROOT / "data" / "v4" / "diag"

LADDER = [("core", "v5.0 lõi"), ("v50", "v5.0 + NWP"), ("L2", "L2 (2 LightGBM)"), ("v5U", "v5U (L2 + 1 U-Net)"),
          ("x5s", "X5s (L2 + 9 CNN + 3 GNN)"), ("u1", "u1 riêng lẻ (tham chiếu)")]
PAIRS = [("v50-core", "v5.0 + NWP − v5.0 lõi"), ("L2-v50", "L2 − v5.0 + NWP"), ("v5U-L2", "v5U − L2"),
         ("x5s-v5U", "X5s − v5U"), ("u1-L2", "u1 − L2"), ("v5U-u1", "v5U − u1")]
SETS = [("A", None), ("B", "v5.0 + NWP"), ("AND", "Giao"), ("AonlyB", "Chỉ {m}"), ("BonlyA", "Chỉ v5.0"), ("OR", "Hợp")]
LAB_KEY = {"L0": "vn", "LU": "lu"}
LAB_NAME = {"L0": "VNFire L0", "LU": "LU"}


def rj(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ranks(score: np.ndarray) -> np.ndarray:
    """Hạng 1..N trong từng ngày, điểm cao trước, hoà thì giữ thứ tự ô (đúng hàm rk của union_study.py)."""
    o = np.argsort(-score, axis=1, kind="stable")
    r = np.empty_like(o)
    r[np.arange(len(o))[:, None], o] = np.arange(1, N + 1)
    return r


# ───────── định dạng đúng như hai file .md để đối chiếu từng dòng ─────────
def vi(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def pc(x: float) -> str:
    return vi(100 * x) + " %"


def signed(x: float, d: int = 1) -> str:
    x = round(x, d) + 0.0
    return ("+" if x > 0 else "−" if x < 0 else "") + vi(abs(x), d)


def ci_pt(d: dict) -> str:
    return f"{signed(100 * d['est'])} [{signed(100 * d['ci'][0])}; {signed(100 * d['ci'][1])}]"


class Checker:
    def __init__(self) -> None:
        self.rows = 0
        self.nums = 0

    def row(self, text: str, line: str, where: str) -> None:
        if line not in text:
            raise SystemExit(f"KHÔNG KHỚP {where}: không thấy dòng\n  {line}")
        self.rows += 1

    def close(self, a: float, b: float, tol: float, what: str) -> None:
        if abs(a - b) > tol:
            raise SystemExit(f"KHÔNG KHỚP {what}: {a} so với {b}")
        self.nums += 1


def load_scores(src: Path) -> tuple[np.ndarray, dict, dict, dict]:
    """(T ngày đầu khung, điểm xếp hạng, xác suất hiệu chuẩn, ngưỡng) theo [mô hình][khung]."""
    c = src / "_cache"
    x, u, v = (np.load(p) for p in (c / "x5s_clean.npz", c / "v5u" / "v5u_79d_seed99.npz", c / "v50_clean.npz"))
    T = x["T"]
    assert (u["T"] == T).all() and (v["T"] == T).all() and len(T) == 79 and (np.diff(T) == 1).all()
    man = {"X5s": rj(c / "s2/models/manifest.json")["windows"], "v5U": rj(c / "manifest.json")["windows"]}
    raw: dict = {m: {} for m in MODELS}
    cal: dict = {m: {} for m in MODELS}
    thr: dict = {m: {} for m in MODELS}
    for h, k in WINDOWS.items():
        nd = 79 - k + 1
        for m, a in (("X5s", x["p"]), ("v5U", u["p"])):
            w = man[m][h]
            raw[m][h] = a[:nd, k - 1].astype(np.float64)
            cal[m][h] = np.interp(a[:nd, k - 1], w["calibration"]["x"], w["calibration"]["y"])
            thr[m][h] = float(w["threshold_f1_calibrated"])
        thr["v50"][h] = float(rj(src / "_union_study" / f"res_{h}.json")["thresholds"]["used"]["v50"])
        if k > 1:  # quy đổi cộng dồn từ xác suất từng ngày đã hiệu chuẩn: 1 - prod(1 - p_j)
            # nwp[ngày đích, tầm]: ngày thứ j của khung lấy dự báo phát trước j + 1 ngày, tức cùng một tối phát hành
            p = 1 - np.prod([1 - v["nwp"][j : j + nd, j].astype(np.float64) for j in range(k)], axis=0)
            raw["v50"][h] = cal["v50"][h] = p

    def table(name: str, col: str) -> np.ndarray:
        d = pd.read_parquet(DIAG / name, columns=["T", "cell", col])
        d = d[d["T"].isin(T)]
        assert len(d) == 79 * N
        a = np.empty((79, N), np.float32)
        a[np.searchsorted(T, d["T"].to_numpy()), d["cell"].to_numpy()] = d[col].to_numpy()
        return a

    # 24h của v5.0: file dự báo đã chốt của repo (đúng nguồn mà bảng chính của COMPARE_SHARED2 dùng)
    cal["v50"]["24h"] = table("test_lead1_nwp_2025-01-01_2026-12-10_release.parquet", "R_v50")
    raw["v50"]["24h"] = table("raw_nwp_lead1_test.parquet", "raw_v50")
    thr["v50"]["24h"] = float(rj(ROOT / "models/v4/meta.json")["thresholds"]["fire_nwp"]["1"])
    return T, raw, cal, thr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/Project/compare_shared2_out")
    src = Path(ap.parse_args().src)
    un = src / "_union_study"
    cmp_md, uni_md = ((p).read_text(encoding="utf-8") for p in (src / "COMPARE_SHARED2.md", un / "UNION_STUDY.md"))
    data, checks = rj(src / "compare_data.json")["v5u"], rj(un / "checks.json")
    res = {h: rj(un / f"res_{h}.json") for h in WINDOWS}
    ck = Checker()

    T, raw, cal, thr = load_scores(src)
    feat = ROOT / "data/v4/cube/feat"
    dates = [str(pd.Timestamp(d).date()) for d in np.load(feat / "dates.npy")[T]]
    assert dates[0] == "2026-09-23" and dates[-1] == "2026-12-10" and np.load(feat / "label_valid.npy")[T].all()
    Y = {"L0": np.asarray(np.load(feat / "y_fire.npy", mmap_mode="r")[T]) > 0,
         "LU": np.asarray(np.load(src / "_cache/y_lu_labels.npy", mmap_mode="r")[T]) > 0}

    # ───── gói dự đoán + tính lại precision/recall từ chính gói ─────
    pack: dict[str, np.ndarray] = {"dates": np.array(dates), **{f"y_{l}": np.packbits(Y[l], axis=1) for l in LABELS}}
    for h, k in WINDOWS.items():
        nd = 79 - k + 1
        YW = {l: np.stack([Y[l][i : i + k].any(0) for i in range(nd)]) for l in LABELS}
        for m in MODELS:
            r = ranks(raw[m][h])
            alert = np.asarray(cal[m][h], np.float32) >= np.float32(thr[m][h])
            n = alert.sum(1)
            assert ((r <= n[:, None]) == alert).all(), f"{m} {h}: vượt ngưỡng phải là n ô đầu bảng xếp hạng"
            # lưu theo thứ hạng (ô xếp từ cao xuống thấp): xác suất thành dãy giảm dần nên nén còn rất nhỏ
            order = np.argsort(r, axis=1)
            pack[f"order_{m}_{h}"] = order.astype(np.uint16)
            pack[f"p_sorted_{m}_{h}"] = np.rint(np.take_along_axis(np.asarray(cal[m][h], np.float64), order, 1) * P_SCALE).astype(np.uint16)
            pack[f"n_alert_{m}_{h}"] = n.astype(np.uint16)
            for l in LABELS:
                pos = YW[l].sum()
                pair = res[h]["pairs"]["X5s" if m == "X5s" else "v5U"]
                ref = pair["native"][l]["B" if m == "v50" else "A"]
                ck.close(n.sum() / nd, ref["cells_day"], 1e-5, f"{m} {h} {l} ô/ngày")
                ck.close((alert & YW[l]).sum() / pos, ref["R"], 1e-5, f"{m} {h} {l} recall")
                ck.close((alert & YW[l]).sum() / n.sum(), ref["P"], 1e-5, f"{m} {h} {l} precision")
                ck.close(((r <= 143) & YW[l]).sum() / pos, pair["fixedK"][l]["143"]["B" if m == "v50" else "A"]["R"], 1e-5,
                         f"{m} {h} {l} recall 143")
                ck.close(average_precision_score(YW[l].ravel(), raw[m][h].ravel()), res[h]["label"][l]["ap"][m], 2e-5, f"{m} {h} {l} PR-AUC")

    # ───── bậc thang 79 / 49 ngày, bootstrap, S-NPP: đối chiếu từng dòng với COMPARE_SHARED2.md ─────
    cum, m24 = data["cumulative"], data["main24"]

    def ladder(win: str, extra: list) -> list[dict]:
        rows = []
        for key, name in LADDER + extra:
            r = {"key": key, "name": name}
            for l in LABELS:
                for h in WINDOWS:
                    z = cum[h][win][LAB_KEY[l]]["models"][key]
                    r.setdefault("ap", {}).setdefault(l, {})[h] = z["ap"]
                    r.setdefault("r143", {}).setdefault(l, {})[h] = z["R143"]
            ck.row(cmp_md, f"| {name} | " + " | ".join(vi(r["ap"][l][h], 3) for l in LABELS for h in WINDOWS) + " |", f"PR-AUC {win}")
            if win == "d79":
                ck.row(cmp_md, f"| {name} | " + " | ".join(pc(r["r143"][l][h]) for l in LABELS for h in WINDOWS) + " |", "R@143 79 ngày")
            rows.append(r)
        return rows

    l79 = ladder("d79", [])
    l49 = ladder("d49", [("v5U_pkl", "v5U từ file .pkl gốc (đối chứng)")])
    metrics = ("ap", "roc", "R143", "R143_new")
    main24 = []
    for key, name in LADDER:
        z = {l: {q: m24["all"][LAB_KEY[l]]["models"][key][q] for q in metrics} for l in LABELS}
        ck.row(cmp_md, f"| {name} | " + " | ".join(f"{vi(z[l]['ap'], 3)} | {vi(z[l]['roc'], 3)} | {pc(z[l]['R143'])} | {pc(z[l]['R143_new'])}"
                                                  for l in LABELS) + " |", "bốn chỉ số 24h")
        main24.append({"key": key, "name": name, **z})

    def boot(block: dict, pair: str, qs) -> dict:
        a, b = pair.split("-")
        return {q: {"est": block["models"][a][q] - block["models"][b][q], "ci": block["ci95"][pair][q]} for q in qs}

    def f3(d: dict) -> str:
        return f"{signed(d['est'], 3)} [{signed(d['ci'][0], 3)}; {signed(d['ci'][1], 3)}]"

    def verdict(d: dict) -> str:
        # đọc từ số đã làm tròn 6 chữ số của nguồn: khoảng tin cậy chứa 0 hay không
        return "Khác 0" if d["ci"][0] > 0 or d["ci"][1] < 0 else "Chưa phân biệt được"

    boot24, boot4872, snpp_boot = [], [], []
    for pair, name in PAIRS:
        for l in LABELS:
            b = boot(m24["all"][LAB_KEY[l]], pair, metrics)
            ck.row(cmp_md, f"| {name} | {LAB_NAME[l]} | {f3(b['ap'])} | {f3(b['roc'])} | {ci_pt(b['R143'])} | {ci_pt(b['R143_new'])} | {verdict(b['ap'])} |",
                   "bootstrap 24h")
            boot24.append({"pair": pair, "name": name, "label": l, **b, "verdict": verdict(b["ap"])})
            if pair in cum["48h"]["d79"][LAB_KEY[l]]["ci95"]:
                w = {h: boot(cum[h]["d79"][LAB_KEY[l]], pair, ("ap",))["ap"] for h in ("48h", "72h")}
                ck.row(cmp_md, f"| {name} | {LAB_NAME[l]} | {f3(w['48h'])} | {verdict(w['48h'])} | {f3(w['72h'])} | {verdict(w['72h'])} |", "bootstrap 48/72h")
                boot4872.append({"pair": pair, "name": name, "label": l, **{h: {**w[h], "verdict": verdict(w[h])} for h in w}})
            if pair in ("v50-core", "L2-v50", "v5U-L2", "x5s-v5U"):
                s = {g: boot(m24[g][LAB_KEY[l]], pair, ("ap",))["ap"] for g in ("con_snpp", "mat_snpp")}
                ck.row(cmp_md, f"| {name} | {LAB_NAME[l]} | {f3(s['con_snpp'])} | {verdict(s['con_snpp'])} | {f3(s['mat_snpp'])} | {verdict(s['mat_snpp'])} |",
                       "bootstrap S-NPP")
                snpp_boot.append({"pair": pair, "name": name, "label": l, "con": {**s["con_snpp"], "verdict": verdict(s["con_snpp"])},
                                  "mat": {**s["mat_snpp"], "verdict": verdict(s["mat_snpp"])}})
    snpp_rows = []
    for key, name in LADDER:
        z = {l: {g: m24[f"{g}_snpp"][LAB_KEY[l]]["models"][key]["ap"] for g in ("con", "mat")} for l in LABELS}
        ck.row(cmp_md, f"| {name} | " + " | ".join(vi(z[l][g], 3) for l in LABELS for g in ("con", "mat")) + " |", "PR-AUC theo S-NPP")
        snpp_rows.append({"key": key, "name": name, "ap": z})
    snpp_groups = {g: {"days": m24[f"{g}_snpp"]["days"], "from": m24[f"{g}_snpp"]["from"], "to": m24[f"{g}_snpp"]["to"],
                       "base": {l: m24[f"{g}_snpp"][LAB_KEY[l]]["base"] for l in LABELS}} for g in ("con", "mat")}
    assert (snpp_groups["con"]["days"], snpp_groups["mat"]["days"], snpp_groups["mat"]["from"]) == (41, 38, SNPP_LOST)

    # ───── Hợp / Giao / 3 tầng / cùng ngân sách K: đối chiếu với UNION_STUDY.md ─────
    union: dict = {}
    keep = ("cells_day", "R", "P", "F1", "R_new", "P3x3", "P_ci")
    for h in WINDOWS:
        for m in ("X5s", "v5U"):
            P = res[h]["pairs"][m]
            for l in LABELS:
                w = f"UNION {h} {m} {l}"
                sets = []
                for q, nm in SETS + [("A_next", "*{m} hạ ngưỡng, thêm đúng số ô của tầng 3*")]:
                    z = P["native"][l][q]
                    name = (nm or m).format(m=m)
                    ck.row(uni_md, f"| {name} | {vi(z['cells_day'])} | {pc(z['R'])} | {pc(z['P'])} [{vi(100 * z['P_ci'][0])}; {vi(100 * z['P_ci'][1])}] | "
                                   f"{vi(z['F1'], 3)} | {pc(z['R_new'])} | {pc(z['P3x3'])} |", w)
                    sets.append({"key": q, "name": name.strip("*"), **{f: z[f] for f in keep}})
                matched = {}
                for q, nm in (("OR", "Hợp"), ("AND", "Giao")):
                    z = P["native_matched"][l][q]
                    d = z["set-A_global"]
                    ck.row(uni_md, f"| {nm} | {vi(z['set']['cells_day'])} | {pc(z['set']['R'])} | {pc(z['A_global']['R'])} | {ci_pt(d['dR'])} | {ci_pt(d['dP'])} |", w)
                    matched[q] = {"cells_day": z["set"]["cells_day"], "R_set": z["set"]["R"], "R_A": z["A_global"]["R"], "dR": d["dR"], "dP": d["dP"]}
                fixed = []
                for K in ("52", "143", "267", "750"):
                    z = P["fixedK"][l][K]
                    ck.row(uni_md, f"| {K} | {pc(z['A']['R'])} | {pc(z['B']['R'])} | {ci_pt(z['OR-A']['dR'])} | {ci_pt(z['AND-A']['dR'])} | "
                                   f"({vi(z['blend_logit_w'], 2)}) {ci_pt(z['blend_logit-A']['dR'])} | ({vi(z['blend_rank_w'], 2)}) {ci_pt(z['blend_rank-A']['dR'])} |", w)
                    fixed.append({"K": int(K), "R_A": z["A"]["R"], "R_B": z["B"]["R"], "OR": z["OR-A"]["dR"], "AND": z["AND-A"]["dR"],
                                  "blend_logit": {"w": z["blend_logit_w"], **z["blend_logit-A"]["dR"]}, "blend_rank": {"w": z["blend_rank_w"], **z["blend_rank-A"]["dR"]}})
                union.setdefault(h, {}).setdefault(m, {})[l] = {"sets": sets, "tier3_minus_next_dP": P["native"][l]["tier3-A_next"]["dP"],
                                                                "matched": matched, "fixedK": fixed}
    union_snpp = []
    for m in ("X5s", "v5U"):
        for g, nm in (("con", "Còn S-NPP, 41 ngày"), ("mat", "Mất S-NPP, 38 ngày")):
            for l in LABELS:
                q = checks[m][g][l]
                t3, nx = q["tier3"]["t3"]["P"], q["tier3"]["next"]["P"]
                ck.row(uni_md, f"| {m} | {nm} | {l} | {ci_pt(q['OR']['dR'])} | {ci_pt(q['AND']['dR'])} | {pc(t3)} | {pc(nx)} | {ci_pt(q['A-B@143']['dR'])} |", "UNION S-NPP")
                union_snpp.append({"model": m, "group": g, "label": l, "OR": q["OR"]["dR"], "AND": q["AND"]["dR"], "P_tier3": t3, "P_next": nx,
                                   "A_minus_B_143": q["A-B@143"]["dR"]})

    # ───── ghi ─────
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "predictions_79d.npz", **pack)

    def rd(o):
        if isinstance(o, dict):
            return {k: rd(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [rd(v) for v in o]
        return round(float(o), 6) if isinstance(o, (float, np.floating)) else o

    summary = {
        "schema": "shared2_web_pack.v1",
        "period": {"from": dates[0], "to": dates[-1], "days": {h: 79 - k + 1 for h, k in WINDOWS.items()}, "snpp_lost_from": SNPP_LOST},
        "seed": 99,
        "n_cells": N,
        "p_scale": P_SCALE,
        "grid_sha256": hashlib.sha256("\n".join(load_grid()["grid_id"].astype(str)).encode()).hexdigest(),
        "thresholds": {m: {h: round(thr[m][h], 6) for h in WINDOWS} for m in MODELS},
        "threshold_source": {
            "v5U": "Max F1 trên 01–07/2026, nhãn LU (manifest của gói)",
            "X5s": "Max F1 trên 01–07/2026, nhãn LU (manifest của gói)",
            "v50": "24 giờ: ngưỡng phát hành, Max F1 trên năm 2024, nhãn L0. 48/72 giờ: Max F1 của xác suất quy đổi trên năm 2024, nhãn L0",
        },
        "ladder79": l79, "ladder49": l49, "main24": main24, "boot24": boot24, "boot48_72": boot4872,
        "label_counts24": {l: {q: m24["all"][LAB_KEY[l]][q] for q in ("n_pos", "base", "n_new", "days_new")} for l in LABELS},
        "snpp": {"groups": snpp_groups, "rows": snpp_rows, "boot": snpp_boot},
        "union": union, "union_snpp": union_snpp,
        "limits": [
            {"title": "Bản shared2 là fold F5", "text": "Học đến 31/12/2025, tinh chỉnh trên 01–07/2026. v5.0 học đến hết 2023. Vì vậy chỉ 79 ngày 23/09–10/12/2026 là cả hai bên cùng chưa học."},
            {"title": "Không có fold T", "text": "Gói không có bản học đến 2023, nên không chấm công bằng được 648 ngày kiểm tra và 16 vụ báo chí. Hai phần đó trên web vẫn là số của v5.0."},
            {"title": "Thiếu mùa cao điểm tháng 3–4", "text": "79 ngày này rơi vào tháng 9–12, chưa nói được gì về mùa cháy chính."},
            {"title": "Khác nhãn", "text": "shared2 học nhãn LU (gộp hai vệ tinh, tính cả đất hoang); v5.0 học nhãn L0 (một vệ tinh mỗi ngày, chỉ rừng). Bảng luôn ghi rõ chấm theo nhãn nào."},
            {"title": "Khác kho sai số thời tiết", "text": "v5.0 + NWP dùng error_pools_2024, shared2 dùng error_pools_v3_2024. Cho v5.0 dùng đúng thời tiết của shared2 thì khoảng cách vẫn còn."},
            {"title": "38 ngày cuối mất S-NPP", "text": "Từ 03/11/2026 nhãn chỉ còn vệ tinh NOAA-20. Mùa và tỷ lệ cháy cũng đổi cùng lúc, nên không quy riêng mức giảm cho việc mất vệ tinh."},
            {"title": "Đích dự báo khác nhau", "text": "v5.0 dự báo từng ngày, shared2 học thẳng cửa sổ cộng dồn. Phép quy đổi 1 − ∏(1 − p) coi các ngày độc lập, có thể bất lợi cho v5.0 ở 48 và 72 giờ."},
            {"title": "Không dùng để chọn mô hình", "text": "79 ngày này nằm trong tập kiểm tra đã chốt, chỉ để đối chiếu."},
        ],
        "sources": {str(p.relative_to(src)).replace("\\", "/"): sha(p) for p in (
            src / "COMPARE_SHARED2.md", src / "compare_data.json", un / "UNION_STUDY.md", *(un / f"res_{h}.json" for h in WINDOWS), un / "checks.json",
            src / "_cache/x5s_clean.npz", src / "_cache/v5u/v5u_79d_seed99.npz", src / "_cache/v50_clean.npz")},
        "verified": {"md_rows_matched": ck.rows, "numbers_recomputed": ck.nums},
    }
    (OUT / "summary.json").write_text(json.dumps(rd(summary), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for f in ("predictions_79d.npz", "summary.json"):
        print(f"{f}: {(OUT / f).stat().st_size:,} byte")
    print("khớp", ck.rows, "dòng bảng .md và", ck.nums, "số tính lại")


if __name__ == "__main__":
    main()
