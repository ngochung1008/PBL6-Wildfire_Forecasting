"""Giai đoạn 2 — D0 / D1 / D2 chạy ở máy, $0 Modal, chỉ đọc cache dự báo có sẵn (lead 1, có NWP).

D2  trộn v4.2 + v5.0 (+ X6_combo): trộn xác suất, trộn logit, trộn hạng (ECDF khớp trên val, không dùng nhãn).
    Trọng số CHỈ chọn trên val 2024 (PR-AUC chặt). Độ ổn định: khớp trên tháng chẵn → chấm tháng lẻ và ngược lại,
    và trọng số tốt nhất theo từng quý 2024. 2023 ngoài mẫu: chưa có (mô hình phát hành đã train ≤ 2023).
    Mọi điểm trộn được hiệu chuẩn lại bằng isotonic khớp trên val trước khi tính Brier / ngưỡng.
D1  điểm vận hành: ngưỡng Max F1 / F1.5 / F2 chọn trên val rồi áp lên test; ngân sách K ô/ngày
    (52, 140, 279, 293, 750); so Kiểm lâm (Nesterov ≥ III/IV/V mô phỏng) cùng diện tích, cùng ngày.
D0  chấm song song: (a) chuẩn gốc ô-ngày chặt; (b) cấp vụ cháy, dung sai 3×3 ô / ±1 ngày (định nghĩa ở write_md).
Ép: vụ cháy báo chí — phân vị hạng ô và tốt nhất trong 3×3 ngày cháy, theo từng mô hình.

test 2025+ chỉ được CHẤM sau khi mọi lựa chọn đã chốt trên val; không có tham số nào học từ test.
Chạy:  PYTHONPATH=. python -X utf8 scripts/stage2_local_d012.py        (~10 phút, ~6 GB RAM)
"""

from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.features.fwi import nesterov_class  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402

DIAG = ROOT / "data/v4/diag"
EXP = ROOT / "reports/v6/exp"
FEAT = ROOT / "data/v4/cube/feat"
OUT = ROOT / "reports/v6/stage2"
N = 2793
BUDGETS = (52, 140, 279, 293, 750)
DATE0 = pd.Timestamp("2011-01-01")
BOOT_REPS = 200
t_start = time.time()


def log(*a):
    print(f"[{time.time() - t_start:6.0f}s]", *a, flush=True)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ─────────────────────────── dữ liệu ───────────────────────────
def to2d(T, cell, cols: dict[str, np.ndarray]):
    days = np.unique(T)
    assert len(T) == len(days) * N, "cache phải đủ mọi ô mỗi ngày"
    di = np.searchsorted(days, T)
    out = {}
    for k, v in cols.items():
        a = np.zeros((len(days), N), dtype=v.dtype)
        a[di, cell] = v
        out[k] = a
    return days, out


def load_val():
    c = pd.read_parquet(DIAG / "val_lead1_2024_v6.parquet", columns=["T", "cell", "y", "p_v5", "p_v42"])
    s = pd.read_parquet(DIAG / "v6_val_scores.parquet", columns=["T", "cell", "X6_combo", "S2_global[X6_combo+X4+X0b]"])
    assert (s["T"].to_numpy() == c["T"].to_numpy()).all() and (s["cell"].to_numpy() == c["cell"].to_numpy()).all()
    days, d = to2d(c["T"].to_numpy(), c["cell"].to_numpy(), {
        "y": c["y"].to_numpy().astype(bool), "v42": c["p_v42"].to_numpy(np.float64), "v50": c["p_v5"].to_numpy(np.float64),
        "X6": s["X6_combo"].to_numpy(np.float64), "S2": s["S2_global[X6_combo+X4+X0b]"].to_numpy(np.float64)})
    return days, d


def load_test():
    c = pd.read_parquet(DIAG / "test_lead1_nwp_2025-01-01_2026-12-10_release.parquet")
    s = pd.read_parquet(DIAG / "v6_test_scores.parquet", columns=["T", "cell", "X6_combo", "S2"])
    assert (s["T"].to_numpy() == c["T"].to_numpy()).all() and (s["cell"].to_numpy() == c["cell"].to_numpy()).all()
    days, d = to2d(c["T"].to_numpy(), c["cell"].to_numpy(), {
        "y": c["y"].to_numpy().astype(bool), "v42": c["R_v42"].to_numpy(np.float64), "v50": c["R_v50"].to_numpy(np.float64),
        "X6": s["X6_combo"].to_numpy(np.float64),
        # S2 val = logit khớp chéo; S2 test = predict_proba của LR khớp trên toàn 2024 → đưa về logit cho cùng thang
        "S2": logit(s["S2"].to_numpy())})
    return days, d


# ─────────────────────────── chỉ số ───────────────────────────
def day_rank(S2d):
    """hạng trong ngày (1 = rủi ro nhất), phá hoà theo thứ tự ô như compare_kiemlam (method='first')."""
    o = np.argsort(-S2d, axis=1, kind="stable")
    r = np.empty_like(o)
    r[np.arange(S2d.shape[0])[:, None], o] = np.arange(1, S2d.shape[1] + 1)[None, :]
    return r


def prf(y, a):
    tp = int((a & y).sum())
    na = int(a.sum())
    p, r = tp / max(na, 1), tp / max(int(y.sum()), 1)
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "alerts": na}


def best_fbeta_thr(y, p, beta):
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    last = np.r_[ps[1:] != ps[:-1], True]  # chỉ cắt giữa hai giá trị khác nhau
    tp, k, thr = tp[last], k[last], ps[last]
    P, R, b2 = tp / k, tp / max(ys.sum(), 1), beta**2
    F = (1 + b2) * P * R / np.maximum(b2 * P + R, 1e-12)
    return float(thr[int(np.argmax(F))])


def iso_fit(s, y):
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)


def cal_with_tiebreak(iso, s):
    """xác suất hiệu chuẩn (dùng cho Brier / ngưỡng). Xếp hạng luôn dùng điểm thô nên bậc thang isotonic không ảnh hưởng."""
    return iso.predict(s.ravel()).reshape(s.shape)


def core_metrics(Y, S, PC=None):
    y, s = Y.ravel(), S.ravel()
    o = {"roc": float(roc_auc_score(y, s)), "pr": float(average_precision_score(y, s))}
    if PC is not None:
        o["brier"] = float(np.mean((PC.ravel() - y) ** 2))
    R = day_rank(S)
    for k in (1, 2, 5, 10):
        o[f"top{k}"] = float(((R <= round(N * k / 100)) & Y).sum() / Y.sum())
    o["rbar"] = float(np.mean([o[f"top{k}"] for k in (1, 2, 5, 10)]))
    nd = Y.shape[0]
    for K in BUDGETS:
        a = R <= K
        m = prf(Y, a)
        o[f"K{K}"] = {"P": m["P"], "R": m["R"], "F1": m["F1"]}
    o["n_days"], o["n_pos"] = int(nd), int(Y.sum())
    return o, R


# ─────────────────────────── D2: trộn ───────────────────────────
def transforms(dv, dt):
    """3 thang trộn cho 3 thành phần; ECDF khớp trên điểm val (không nhãn) và áp nguyên cho test."""
    comps = ("v42", "v50", "X6")
    out = {"prob": ({k: dv[k] for k in comps}, {k: dt[k] for k in comps}),
           "logit": ({k: logit(dv[k]) for k in comps}, {k: logit(dt[k]) for k in comps})}
    rv, rt = {}, {}
    for k in comps:
        srt = np.sort(dv[k].ravel())
        rv[k] = np.searchsorted(srt, dv[k], side="right") / srt.size
        rt[k] = np.searchsorted(srt, dt[k], side="right") / srt.size
    out["rank"] = (rv, rt)
    return out


def weight_grid():
    g2 = [(round(1 - w, 2), round(w, 2), 0.0) for w in np.arange(0, 1.0001, 0.05)]
    g3 = [(a / 10, b / 10, (10 - a - b) / 10) for a, b in product(range(11), range(11)) if a + b <= 10 and a + b < 10]
    return g2, g3


def mix(Z, w):
    return w[0] * Z["v42"] + w[1] * Z["v50"] + w[2] * Z["X6"]


def search(Y, Z, grid, rows):
    """trả về (w tốt nhất, PR-AUC) trên các ngày `rows` (mask theo ngày)."""
    y = Y[rows].ravel()
    best = (None, -1.0)
    for w in grid:
        pr = average_precision_score(y, mix(Z, w)[rows].ravel())
        if pr > best[1]:
            best = (w, float(pr))
    return best


def d2(days_v, dv, dt):
    Y = dv["y"]
    months = (DATE0 + pd.to_timedelta(days_v, unit="D")).month.to_numpy()
    q = (months - 1) // 3
    even = months % 2 == 0
    g2, g3 = weight_grid()
    T = transforms(dv, dt)
    res = {}
    single_fold = {k: [float(average_precision_score(Y[m].ravel(), dv[k][m].ravel())) for m in (~even, even)]
                   for k in ("v42", "v50", "X6", "S2")}
    for kind, (Zv, _) in T.items():
        for nm, grid in (("2", g2), ("3", g3)):
            key = f"{kind}{nm}"
            w_full, pr_full = search(Y, Zv, grid, np.ones(len(days_v), bool))
            folds = []
            for fit_m, app_m in ((even, ~even), (~even, even)):
                w, _ = search(Y, Zv, grid, fit_m)
                folds.append({"w": w, "pr_oos": float(average_precision_score(Y[app_m].ravel(), mix(Zv, w)[app_m].ravel()))})
            quarters = []
            for qi in range(4):
                m = q == qi
                w, pr = search(Y, Zv, grid, m)
                quarters.append({"q": qi + 1, "n_pos": int(Y[m].sum()), "w": w, "pr": pr})
            res[key] = {"w": w_full, "pr_val_in_sample": pr_full, "folds": folds, "quarters": quarters}
            log("D2", key, w_full, round(pr_full, 4), [f["w"] for f in folds])
    res["_single_fold_pr"] = single_fold  # fold 0 = tháng lẻ (khớp trên chẵn), fold 1 = tháng chẵn
    return res, T


# ─────────────────────────── D0: dung sai không–thời gian ───────────────────────────
def nbr_table(g):
    la = np.round(g["lat_center"].to_numpy() * 10).astype(int)
    lo = np.round(g["lon_center"].to_numpy() * 10).astype(int)
    key = {(a, b): i for i, (a, b) in enumerate(zip(la, lo))}
    nb = np.full((N, 9), -1, dtype=np.int64)
    for i in range(N):
        j = 0
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                c = key.get((la[i] + da, lo[i] + db))
                if c is not None:
                    nb[i, j] = c
                    j += 1
    return nb


def dilate(X, nb):
    out = np.zeros_like(X)
    for j in range(nb.shape[1]):
        idx = nb[:, j]
        ok = idx >= 0
        out[:, ok] |= X[:, idx[ok]]
    return out


class Events:
    """Vụ cháy = thành phần liên thông của các ô-ngày cháy (nhãn gốc) khi nối hai ô-ngày nếu cách nhau ≤ 1 ô theo
    mỗi chiều (lân cận 3×3) VÀ ≤ 1 ngày lịch. Một vụ có thể kéo dài nhiều ngày / nhiều ô. Định nghĩa chỉ dùng nhãn,
    giống nhau cho mọi mô hình."""

    def __init__(self, days, Y, nb):
        self.d0 = int(days.min())
        L = int(days.max()) - self.d0 + 1
        self.valid = np.zeros(L, bool)
        self.valid[days - self.d0] = True
        self.Yf = np.zeros((L, N), bool)
        self.Yf[days - self.d0] = Y
        self.nb, self.L = nb, L
        t, c = np.nonzero(self.Yf)
        self.t, self.c = t, c
        Id = -np.ones((L, N), dtype=np.int64)
        Id[t, c] = np.arange(len(t))
        src, dst = [], []
        for dt in (0, 1):
            ok_t = t + dt < L
            for j in range(9):
                c2 = nb[c, j]
                m = ok_t & (c2 >= 0)
                tgt = Id[np.minimum(t[m] + dt, L - 1), c2[m]]
                k = tgt >= 0
                src.append(np.nonzero(m)[0][k])
                dst.append(tgt[k])
        src, dst = np.concatenate(src), np.concatenate(dst)
        A = coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(t), len(t)))
        self.n_ev, self.lab = connected_components(A, directed=False)
        self.start = np.full(self.n_ev, L, np.int64)
        self.end = np.full(self.n_ev, -1, np.int64)
        np.minimum.at(self.start, self.lab, t)
        np.maximum.at(self.end, self.lab, t)
        self.size = np.bincount(self.lab, minlength=self.n_ev)
        self.n_days = self.end - self.start + 1
        # vùng-thời gian "được tính đúng" cho mỗi ô-ngày cháy: 3×3 ô × {t−1, t, t+1 nếu t+1 ≤ ngày cuối của vụ}
        W = np.zeros((L, N), bool)
        W[np.maximum(t - 1, 0)[t >= 1], c[t >= 1]] = True
        W[t, c] = True
        nxt = (t + 1 <= self.end[self.lab]) & (t + 1 < L)
        W[t[nxt] + 1, c[nxt]] = True
        self.Wsp = dilate(W, nb)

    def full(self, A_days):
        Af = np.zeros((self.L, N), bool)
        Af[self.valid] = A_days
        return Af

    def score(self, A_days):
        Af = self.full(A_days)
        t, c, lab = self.t, self.c, self.lab
        Asp = dilate(Af, self.nb)
        prev = np.zeros(len(t), bool)
        prev[t >= 1] = Asp[t[t >= 1] - 1, c[t >= 1]]
        same = Asp[t, c]
        nxt = (t + 1 <= self.end[lab]) & (t + 1 < self.L)
        after = np.zeros(len(t), bool)
        after[nxt] = Asp[t[nxt] + 1, c[nxt]]
        hit_pc = prev | same | after
        exact = Af[t, c]
        first = t == self.start[lab]
        ev = lambda h: float((np.bincount(lab, weights=h.astype(float), minlength=self.n_ev) > 0).mean())  # noqa: E731
        n_alert = int(Af.sum())
        prec_tol = float((Af & self.Wsp).sum() / max(n_alert, 1))
        prec_strict = float((Af & self.Yf).sum() / max(n_alert, 1))
        r_ev_tol = ev(hit_pc)
        st = np.zeros(len(t), bool)
        st[first] = (prev | same)[first]
        hit_ev = np.bincount(lab, weights=hit_pc.astype(float), minlength=self.n_ev) > 0
        o = {"a_P_celld": prec_strict, "a_R_celld": float(exact.mean()),
             "b_R_celld_tol": float(hit_pc.mean()),
             "b_R_event_exact": ev(exact), "b_R_event_tol": r_ev_tol, "b_R_event_start_tol": ev(st),
             "b_P_alert_tol": prec_tol, "alerts_day": n_alert / self.valid.sum(),
             "b_R_event_tol_size>=3": float(hit_ev[self.size >= 3].mean()),
             "b_R_event_tol_size>=10": float(hit_ev[self.size >= 10].mean()),
             "b_R_event_tol_days>=2": float(hit_ev[self.n_days >= 2].mean())}
        o["a_F1"] = 2 * prec_strict * o["a_R_celld"] / max(prec_strict + o["a_R_celld"], 1e-12)
        o["b_F1_tol"] = 2 * prec_tol * r_ev_tol / max(prec_tol + r_ev_tol, 1e-12)
        return o

    def summary(self):
        return {"n_events": int(self.n_ev), "n_pos_celldays": int(len(self.t)),
                "median_celldays": float(np.median(self.size)), "share_single_cellday": float((self.size == 1).mean()),
                "share_one_day": float((self.n_days == 1).mean()), "p90_celldays": float(np.quantile(self.size, 0.9)),
                "max_celldays": int(self.size.max()), "share_tol_area": float(self.Wsp[self.valid].mean()),
                "n_size>=3": int((self.size >= 3).sum()), "n_size>=10": int((self.size >= 10).sum()),
                "n_days>=2": int((self.n_days >= 2).sum())}


# ─────────────────────────── vụ báo chí ───────────────────────────
def _frozen_ok(e: pd.DataFrame) -> pd.Series:
    """25/12/2026: vụ thêm sau khi chốt bộ đánh giá (curated_after_freeze) hoặc bị loại khi sửa tay (excluded_reason)
    không bao giờ được chọn vào bộ vụ đánh giá; bộ 16 vụ test đã chốt giữ nguyên."""
    ok = pd.Series(True, index=e.index)
    if "curated_after_freeze" in e:
        ok &= ~e["curated_after_freeze"].fillna(False).astype(bool)
    if "excluded_reason" in e:
        ok &= e["excluded_reason"].isna()
    return ok


def press_events(g):
    """vụ báo chí val/test có ngày chính xác, trong lưới rừng, không trùng, không cờ xấu. Cột `geo_ok` = định vị tới
    xã / toạ độ / huyện sai số ≤ 12 km (nhóm chính); vụ chỉ định vị tới tỉnh giữ lại làm nhóm tham khảo."""
    e = pd.read_parquet(ROOT / "data/v4/interim/press_events_v6.parquet")
    bad = ("non_forest", "multi_site", "month_only", "approx_date")
    m = ((e["kind"] == "press") & e["dup_of_event_id"].isna() & e["split"].isin(["val_2024", "test_2025plus"])
         & e["in_forest_grid"].fillna(False).astype(bool) & (e["date_precision"] == "day")
         & ~e["flags"].fillna("").str.contains("|".join(bad)) & _frozen_ok(e))
    e = e[m].copy()
    e["geo_ok"] = (e["geo_level"].isin(["commune", "catalog_coords", "given_coords"])
                   | ((e["geo_level"] == "district") & (e["geo_err_km"] <= 12))).to_numpy()
    pos = {gid: i for i, gid in enumerate(g["grid_id"].astype(str))}
    e["c"] = e["grid_id_010"].astype(str).map(pos)
    e["T"] = ((pd.to_datetime(e["fire_date"]) - DATE0).dt.days).astype(int)
    return e[e["c"].notna()].astype({"c": int})


def press_table(ev, split_name, days, ranks: dict[str, np.ndarray], nb):
    rows = []
    for r in ev[ev["split"] == split_name].itertuples():
        i = np.searchsorted(days, r.T)
        if i >= len(days) or days[i] != r.T:
            continue  # ngày không có nhãn hợp lệ / không có dự báo
        rec = {"event_id": r.event_id, "origin": r.origin, "split": split_name, "geo_ok": bool(r.geo_ok), "fire_date": str(pd.Timestamp(r.fire_date).date()),
               "sat": bool(r.sat_detected) if pd.notna(r.sat_detected) else None}
        nbs = nb[r.c][nb[r.c] >= 0]
        for k, R in ranks.items():
            rec[k] = float(R[i, r.c] / N * 100)
            rec[k + "_3"] = float(R[i, nbs].min() / N * 100)
        rows.append(rec)
    return pd.DataFrame(rows)


def press_summary(df, cols):
    out = {}
    g = df["geo_ok"].to_numpy()
    for sub, m in (("geo_ok (chính)", g), ("geo_ok · manual_seed", g & (df["origin"] == "manual_seed").to_numpy()),
                   ("geo_ok · vệ tinh bỏ sót", g & (df["sat"] == False).to_numpy()),  # noqa: E712
                   ("tham khảo: cả vụ định vị cấp tỉnh", np.ones(len(df), bool))):
        d = df[m]
        out[sub] = {"n": int(len(d))}
        for k in cols:
            for suf in ("", "_3"):
                v = d[k + suf].to_numpy()
                out[sub][k + suf] = {"median": float(np.median(v)) if len(v) else None,
                                     "top5": int((v <= 5).sum()), "top10": int((v <= 10).sum())}
    return out


# ─────────────────────────── bootstrap theo khối ngày ───────────────────────────
def boot_delta(Y, Sa, Sb, Ra, Rb, reps=BOOT_REPS, block=7, seed=0):
    nd = Y.shape[0]
    rng = np.random.default_rng(seed)
    nbk = int(np.ceil(nd / block))
    dpr, drb = [], []
    hits = lambda R, idx: np.mean([((R[idx] <= round(N * k / 100)) & Y[idx]).sum() / Y[idx].sum() for k in (1, 2, 5, 10)])  # noqa: E731
    for _ in range(reps):
        st = rng.integers(0, nd - block + 1, size=nbk)
        idx = (st[:, None] + np.arange(block)).ravel()[:nd]
        y = Y[idx].ravel()
        dpr.append(average_precision_score(y, Sa[idx].ravel()) - average_precision_score(y, Sb[idx].ravel()))
        drb.append(hits(Ra, idx) - hits(Rb, idx))
    q = lambda v: [float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))]  # noqa: E731
    return {"d_pr_ci90": q(dpr), "d_rbar_ci90": q(drb)}


# ─────────────────────────── chạy ───────────────────────────
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = load_grid()
    nb = nbr_table(g)
    forest = g["is_forest_eligible"].to_numpy(dtype=bool)
    nest = np.load(FEAT / "nesterov_log.npy", mmap_mode="r")
    yall = np.load(FEAT / "y_fire.npy", mmap_mode="r")
    days_v, dv = load_val()
    days_t, dt = load_test()
    log("loaded", dv["y"].shape, dt["y"].shape)

    # ── D2: chọn trọng số trên val ──
    d2res, TR = d2(days_v, dv, dt)
    blends = [k for k in d2res if not k.startswith("_")]
    winner = max(blends, key=lambda k: d2res[k]["pr_val_in_sample"])
    best_by_kind = {kind: max([k for k in blends if k.startswith(kind)], key=lambda k: d2res[k]["pr_val_in_sample"])
                    for kind in ("prob", "logit", "rank")}
    log("winner (val)", winner, d2res[winner]["w"])

    # ── điểm thô (dùng để xếp hạng) cho mọi ứng viên; xác suất hiệu chuẩn = isotonic khớp trên val ──
    cands = {"v42": (dv["v42"], dt["v42"]), "v50": (dv["v50"], dt["v50"]), "X6": (dv["X6"], dt["X6"]),
             "S2": (dv["S2"], dt["S2"])}
    for k in blends:
        kind = k.rstrip("23")
        Zv, Zt = TR[kind]
        cands[k] = (mix(Zv, d2res[k]["w"]), mix(Zt, d2res[k]["w"]))
    served = {"v42", "v50"}  # xác suất đã hiệu chuẩn sẵn (isotonic phát hành, khớp trên val 2024)
    months = (DATE0 + pd.to_timedelta(days_v, unit="D")).month.to_numpy()
    even = months % 2 == 0
    res = {"d2": d2res, "winner": winner, "best_by_kind": best_by_kind, "val": {}, "test": {}, "thr": {}}
    ranks_v, ranks_t, calv_all, calt_all = {}, {}, {}, {}
    for k, (sv, st) in cands.items():
        Yv, Yt = dv["y"], dt["y"]
        iso = iso_fit(sv.ravel(), Yv.ravel())
        calv = sv if k in served else cal_with_tiebreak(iso, sv)
        calt = st if k in served else cal_with_tiebreak(iso, st)
        # Brier val trung thực: isotonic khớp trên nửa kia (tháng chẵn ↔ lẻ), áp cho MỌI ứng viên kể cả v42/v50
        cv = np.empty_like(sv)
        for fit_m, app_m in ((even, ~even), (~even, even)):
            cv[app_m] = iso_fit(sv[fit_m].ravel(), Yv[fit_m].ravel()).predict(sv[app_m].ravel()).reshape(sv[app_m].shape)
        mv, Rv = core_metrics(Yv, sv, cv)
        mt, Rt = core_metrics(Yt, st, calt)
        thr = {b: best_fbeta_thr(Yv.ravel(), calv.ravel(), b) for b in (1.0, 1.5, 2.0)}
        for b, th in thr.items():
            for split, (Y, C, m) in (("val", (Yv, calv, mv)), ("test", (Yt, calt, mt))):
                r = prf(Y, C >= th)
                m[f"F{b:g}max"] = {"thr": th, "P": r["P"], "R": r["R"], "F1": r["F1"],
                                   "Fb": (1 + b * b) * r["P"] * r["R"] / max(b * b * r["P"] + r["R"], 1e-12),
                                   "alerts_day": r["alerts"] / Y.shape[0]}
        res["val"][k], res["test"][k], res["thr"][k] = mv, mt, thr
        ranks_v[k], ranks_t[k], calv_all[k], calt_all[k] = Rv, Rt, calv, calt
        log("metrics", k, "val PR", round(mv["pr"], 4), "test PR", round(mt["pr"], 4))

    # ── bootstrap: người thắng (val) − v5.0 và − v4.2 ──
    prev_json = OUT / "d012_results.json"
    if "--reuse-boot" in sys.argv and prev_json.is_file():
        res["boot"] = json.loads(prev_json.read_text(encoding="utf-8"))["boot"]
        assert all(k.startswith(winner + "-") for k in res["boot"]), "người thắng đổi → phải chạy lại bootstrap"
        log("boot: dùng lại kết quả lần chạy trước (cùng dữ liệu, cùng seed)")
    for ref in (() if res.get("boot") else ("v50", "v42")):
        res.setdefault("boot", {})
        for split, d, R in (("val", dv, ranks_v), ("test", dt, ranks_t)):
            i = 0 if split == "val" else 1
            res["boot"][f"{winner}-{ref}|{split}"] = boot_delta(d["y"], cands[winner][i], cands[ref][i], R[winner], R[ref])
            log("boot", ref, split, res["boot"][f"{winner}-{ref}|{split}"])

    # ── D1: so Kiểm lâm (Nesterov mô phỏng) cùng diện tích ──
    lookup_meta = json.loads((ROOT / "data/v4/lookup/meta.json").read_text(encoding="utf-8"))
    off = int((pd.Timestamp(lookup_meta["t_start"]) - DATE0).days)
    core42_t = np.asarray(np.load(ROOT / "data/v4/lookup/p_v42_l1.npy", mmap_mode="r")[days_t - off], dtype=np.float64)
    core50_t = np.asarray(np.load(ROOT / "data/v4/lookup/p_v50_l1.npy", mmap_mode="r")[days_t - off], dtype=np.float64)
    res["kiemlam"] = {}
    for split, days, d, R in (("val", days_v, dv, ranks_v), ("test", days_t, dt, ranks_t)):
        cls = nesterov_class(np.expm1(np.asarray(nest[days - 1], dtype=np.float64)))  # as-of t0 = T − 1
        Y = d["y"]
        extra = {}
        if split == "test":
            extra = {"core_v42 (như compare_kiemlam.json)": day_rank(core42_t), "core_v50": day_rank(core50_t)}
        allR = {**{k: R[k] for k in ("v42", "v50", "S2", winner, best_by_kind["rank"])}, **extra}
        out = {}
        for lvl, name in ((3, ">=III"), (4, ">=IV"), (5, "V")):
            kl = forest[None, :] & (cls >= lvl)
            kday = kl.sum(axis=1)
            a = prf(Y, kl)
            row = {"kl": {**a, "cells_day": float(kday.mean())}}
            for k, Rk in allR.items():
                b = prf(Y, Rk <= kday[:, None])
                row[k] = {**b, "need_cells_day_for_kl_recall": int(np.ceil(np.quantile(Rk[Y], a["R"])))}
            out[name] = row
        res["kiemlam"][split] = out
        log("kiemlam", split, {n: round(out[n]["kl"]["R"], 3) for n in out})

    # ── D0: dung sai không–thời gian ──
    res["d0"] = {}
    rng = np.random.default_rng(0)
    for split, days, d, R, C in (("val", days_v, dv, ranks_v, calv_all), ("test", days_t, dt, ranks_t, calt_all)):
        E = Events(days, d["y"], nb)
        out = {"_events": E.summary()}
        pers = np.asarray(yall[days - 1]) > 0
        out["persistence (cháy hôm qua)"] = E.score(pers)
        for K in (52, 140):
            rnd = np.zeros_like(d["y"])
            for i in range(len(days)):
                rnd[i, rng.choice(N, K, replace=False)] = True
            out[f"random@{K}"] = E.score(rnd)
        for k in ("v42", "v50", "S2", winner, best_by_kind["rank"]):
            out[f"{k}@thrF1"] = E.score(C[k] >= res["thr"][k][1.0])
            for K in (52, 140):
                out[f"{k}@{K}"] = E.score(R[k] <= K)
        res["d0"][split] = out
        log("D0", split, out["_events"])

    # ── vụ báo chí ──
    ev = press_events(g)
    cols = ["v42", "v50", "S2", winner] + ([best_by_kind["rank"]] if best_by_kind["rank"] != winner else [])
    pt = pd.concat([press_table(ev, "val_2024", days_v, {k: ranks_v[k] for k in cols}, nb),
                    press_table(ev, "test_2025plus", days_t, {k: ranks_t[k] for k in cols}, nb)])
    pt.to_csv(OUT / "press_ranks_d2.csv", index=False, encoding="utf-8")
    res["press"] = {s: press_summary(pt[pt["split"] == s], cols) for s in ("val_2024", "test_2025plus")}
    res["press_cols"] = cols
    (OUT / "d012_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log("done →", OUT / "d012_results.json")


if __name__ == "__main__":
    main()
