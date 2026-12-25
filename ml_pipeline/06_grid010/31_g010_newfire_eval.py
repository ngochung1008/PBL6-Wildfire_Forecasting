"""Grid 0.1° — NEW-FIRE evaluation (step 1) and the new-fire model candidates (step 2). Local CPU.

New fire (as-of t0, window k): the cell's 3x3 had NO fire during t0-6..t0 ('clean', same mask as tiers A/B) and the cell
burns on some day t0+1..t0+k (LU truth). 'new30' = the 3x3 was clean for 30 days (stricter).

Metrics on the CLEAN rows only (positives = new fires, negatives = clean cells that stay fire-free):
  base rate, PR-AUC, lift (= PR-AUC / base rate), ROC-AUC, recall + precision when the top 1/5/10/20 % of clean cells are flagged
Also, so that no candidate buys new fires with the rest:
  all-rows PR-AUC (LU), dTP at v5U's false-alarm count (tier A, tune-year F1 operating point), and
  new-EVENT coverage by tier B = 40 watch zones/day (NMS over clean cells; event = 3x3-connected new-fire cells) and
  by the system (tier A alerts + 40 zones).
Candidates (per fold A = eval 2023, B = eval 2024; window 24/48/72h):
  v5U          the adopted model (reference)
  clim         cell x month fire frequency of the training years (only for the new-fire table)
  v5U+N0       on clean cells: logistic blend of logit(v5U) and logit(N model without ignition features), fitted on the
               tune year's clean rows; other cells keep v5U
  v5U+N        same with the N model WITH ignition features
  v5Ui         v5U rebuilt with ignition features in both LightGBM members (U-cond, U-2018), re-blended with the same U-Net
  v5Ui+N       v5Ui + the N blend on clean cells
  v5U+UN       on clean cells: logistic blend of logit(v5U) and logit(new-fire head of the U-Net u2nf, script 32)
  v5U+UN+N     same with the N model as a third input
Paired day bootstrap (REPS reps) of every difference vs v5U.
Output: data/05_multimodal_fusion/g010/g010_newfire_eval.json
"""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score

os.environ.setdefault("G010_LABEL", "lu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


scr = _mod("scr", "15_g010_v4_screen.py")
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
OUT = G / "g010_newfire_eval.json"
K = {"24h": 1, "48h": 2, "72h": 3}
V5 = {"A": G / "runs_v4screen_foldA_lu", "B": G / "runs_v4screen_lu"}
NF = {"A": G / "runs_newfire_foldA_lu", "B": G / "runs_newfire_lu"}
TRAIN_END = {"A": 2021, "B": 2022}
TOPS = (0.01, 0.05, 0.10, 0.20)
N_ZONES = 40
REPS = int(os.environ.get("NF_REPS", "100"))


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(path: Path):
    return pickle.loads(path.read_bytes())["parts"] if path.is_file() else None


def key(t0, cell, nC):
    return t0.astype(np.int64) * nC + cell.astype(np.int64)


def align(ref_part, other_part, nC):
    """values of other_part['p'] on ref_part rows (NaN where other has no row)."""
    kr, ko = key(ref_part["t0"], ref_part["cell"], nC), key(other_part["t0"], other_part["cell"], nC)
    o = np.argsort(ko)
    pos = np.searchsorted(ko[o], kr)
    pos = np.clip(pos, 0, len(ko) - 1)
    hit = ko[o][pos] == kr
    v = np.full(len(kr), np.nan)
    v[hit] = other_part["p"][o][pos[hit]]
    return v


def unet_p(fold, part_rows, k, dates, tag="u1", head=None):
    f = G / "runs_unet" / f"{tag}_{fold}.pkl"
    if not f.is_file():
        return None
    u = pickle.loads(f.read_bytes())
    head = k - 1 if head is None else head
    off = int(dates.get_loc(pd.Timestamp(u["dates_start"])))
    out = {}
    for part, (t0, cell) in part_rows.items():
        m = {int(t) + off: i for i, t in enumerate(u[f"{part}_t0"])}
        rows = np.array([m.get(int(t), -1) for t in t0])
        assert (rows >= 0).all()
        out[part] = u[f"{part}_p"][rows, head, cell].astype(np.float64)
    return out


def blend_lgb_unet(fold, h, k, members, W, dates):
    """v5U recipe (script 25) with other LightGBM members."""
    rs = [load(NF[fold] / f"{m}_{h}.pkl") for m in members]
    if any(r is None for r in rs):
        return None
    rows = {p: (rs[0][p]["t0"].astype(np.int64), rs[0][p]["cell"].astype(np.int64)) for p in ("tune", "eval")}
    for r in rs[1:]:
        for p in rows:
            assert (r[p]["t0"] == rs[0][p]["t0"]).all() and (r[p]["cell"] == rs[0][p]["cell"]).all()
    pu = unet_p(fold, rows, k, dates)
    X = {p: np.column_stack([logit(np.mean([r[p]["p"] for r in rs], axis=0)), logit(pu[p])]) for p in rows}
    t0, c = rows["tune"]
    lr = LogisticRegression(C=1.0, max_iter=500).fit(X["tune"], (W[t0, c] > 0).astype(np.int8))
    return {p: {"t0": rows[p][0], "cell": rows[p][1], "p": lr.predict_proba(X[p])[:, 1]} for p in rows}, [float(x) for x in lr.coef_[0]]


def add_n_blend(base, extras, clean_of, W, nC):
    """on clean rows: sigmoid(a*logit(base) + sum b_i*logit(extra_i) + c) fitted on the tune clean rows; elsewhere the base.
    extras: list of run parts ({'tune','eval'} -> t0/cell/p, aligned by key) or of arrays already on the base rows."""
    out, X = {}, {}
    for p in ("tune", "eval"):
        cl = clean_of(base[p]["t0"], base[p]["cell"])
        cols = [logit(base[p]["p"][cl])]
        for e in extras:
            pe = e[p] if isinstance(e[p], np.ndarray) else align(base[p], e[p], nC)
            assert np.isfinite(pe[cl]).all(), "a component lacks some clean rows"
            cols.append(logit(pe[cl]))
        X[p] = (cl, np.column_stack(cols))
    cl, Xt = X["tune"]
    t0, c = base["tune"]["t0"][cl], base["tune"]["cell"][cl]
    lr = LogisticRegression(C=1.0, max_iter=500).fit(Xt, (W[t0, c] > 0).astype(np.int8))
    for p in ("tune", "eval"):
        cl, Xp = X[p]
        q = base[p]["p"].astype(np.float64).copy()
        q[cl] = lr.predict_proba(Xp)[:, 1]
        out[p] = {"t0": base[p]["t0"], "cell": base[p]["cell"], "p": q}
    return out, [float(x) for x in lr.coef_[0]] + [float(lr.intercept_[0])]


def tp_at_fp(y, p, fp_budget):
    o = np.argsort(-p, kind="stable")
    ys = y[o]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    i = np.searchsorted(fp, fp_budget, side="right") - 1
    return int(tp[i]) if i >= 0 else 0


def newfire_block(y, s):
    r = {"rows": int(len(y)), "pos": int(y.sum()), "base_rate": round(float(y.mean()), 5),
         "pr_auc": round(float(ap(y, s)), 4), "roc_auc": round(float(roc_auc_score(y, s)), 4)}
    r["lift"] = round(r["pr_auc"] / r["base_rate"], 1)
    o = np.argsort(-s, kind="stable")
    for f in TOPS:
        n = max(int(len(s) * f), 1)
        hit = y[o[:n]].sum()
        r[f"top{int(f * 100)}"] = {"recall": round(float(hit / max(y.sum(), 1)), 4), "precision": round(float(hit / n), 4)}
    return r


def main() -> None:
    t_start = time.time()
    ctx = scr.Ctx()
    S, nC = ctx.S, ctx.nC
    dates = pd.DatetimeIndex(S.dates)
    Y = np.asarray(S.y_fire) > 0
    valid = np.asarray(S.label_valid)
    cs = np.cumsum(Y, axis=0, dtype=np.int32)
    f30 = cs.copy()
    f30[30:] -= cs[:-30]
    clean30 = np.stack([~ctx.R.dilate(f30[t] > 0, 1) for t in range(ctx.nD)])
    res: dict = {}
    for fold in ("A", "B"):
        m_tr = np.asarray(dates.year <= TRAIN_END[fold]) & valid
        mon = np.asarray(dates.month)
        clim = np.zeros((13, nC))
        for mm in range(1, 13):
            clim[mm] = Y[m_tr & (mon == mm)].mean(0)
        for h, k in K.items():
            Yw, _ = ctx.labels("A", k)
            W = Yw > 0
            ref = load(V5[fold] / f"A_new+blendU_{h}.pkl")
            cands = {"v5U": {p: {"t0": ref[p]["t0"].astype(np.int64), "cell": ref[p]["cell"].astype(np.int64),
                                 "p": ref[p]["p"].astype(np.float64)} for p in ("tune", "eval")}}
            weights = {}
            clean_of = lambda t, c: ctx.clean[t, c]  # noqa: E731
            for tag, nm in (("v5U+N0", "N_new+cond"), ("v5U+N", "N_new+ign+cond")):
                npart = load(NF[fold] / f"{nm}_{h}.pkl")
                if npart is not None:
                    cands[tag], weights[tag] = add_n_blend(cands["v5U"], [npart], clean_of, W, nC)
            rows_v = {p: (cands["v5U"][p]["t0"], cands["v5U"][p]["cell"]) for p in ("tune", "eval")}
            un = unet_p(fold, rows_v, k, dates, tag="u2nf", head=2 + k)
            if un is not None:
                cands["v5U+UN"], weights["v5U+UN"] = add_n_blend(cands["v5U"], [un], clean_of, W, nC)
                npart = load(NF[fold] / f"N_new+ign+cond_{h}.pkl")
                if npart is not None:
                    cands["v5U+UN+N"], weights["v5U+UN+N"] = add_n_blend(cands["v5U"], [un, npart], clean_of, W, nC)
            bi = blend_lgb_unet(fold, h, k, ["A_new+ign+cond", "A_new+ign+y18"], W, dates)
            if bi is not None:
                cands["v5Ui"], weights["v5Ui"] = bi
                assert (cands["v5Ui"]["eval"]["t0"] == cands["v5U"]["eval"]["t0"]).all()
                npart = load(NF[fold] / f"N_new+ign+cond_{h}.pkl")
                if npart is not None:
                    cands["v5Ui+N"], weights["v5Ui+N"] = add_n_blend(cands["v5Ui"], [npart], clean_of, W, nC)
            ev = cands["v5U"]["eval"]
            t0, cell = ev["t0"], ev["cell"]
            y = W[t0, cell].astype(np.int8)
            cl7, cl30 = ctx.clean[t0, cell], clean30[t0, cell]
            days = np.unique(t0)
            nd = len(days)
            R: dict = {"weights": weights, "eval_days": nd}
            # ---- new-fire tables
            for sub, m in (("new7", cl7), ("new30", cl30)):
                R[sub] = {"clim": newfire_block(y[m], clim[mon[t0 + 1], cell][m])}
                for nm, c in cands.items():
                    R[sub][nm] = newfire_block(y[m], c["eval"]["p"][m])
            # ---- operating points (tier A: tune-year isotonic + F1 threshold), all rows
            tu = cands["v5U"]["tune"]
            y_tu = W[tu["t0"], tu["cell"]].astype(np.int8)
            alerts = {}
            ops = {}
            for nm, c in cands.items():
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(c["tune"]["p"], y_tu)
                th = best_f1_threshold(y_tu, iso.predict(c["tune"]["p"]))
                a = iso.predict(c["eval"]["p"]) >= th
                alerts[nm] = a
                tp, fp = int((a & (y == 1)).sum()), int((a & (y == 0)).sum())
                newp = (y == 1) & cl7
                ops[nm] = {"alerts_day": round(a.sum() / nd, 1), "tp": tp, "fp": fp, "precision": round(tp / max(tp + fp, 1), 4),
                           "recall": round(tp / max(int(y.sum()), 1), 4), "recall_new7": round(float((a & newp).sum() / max(newp.sum(), 1)), 4),
                           "pr_auc_all": round(float(ap(y, c["eval"]["p"])), 4)}
            R["ops"] = ops
            # ---- new-event coverage: tier B (40 zones/day) and the system (tier A alerts + 40 zones)
            evs = scr.events_by_day(ctx, k, days)
            cov = {}
            for nm, c in cands.items():
                df = pd.DataFrame({"t0": t0, "cell": cell, "p": c["eval"]["p"]})
                sc = scr.scores_by_day(df, nC)
                zb = scr.coverage_per_day(ctx, evs, sc, N_ZONES)
                asys = []
                ad = pd.Series(np.arange(len(t0))).groupby(t0).apply(lambda s: s.to_numpy())
                for d in days:
                    lab, n = evs[int(d)]
                    if n == 0:
                        asys.append((d, 0, 0))
                        continue
                    flag = np.zeros(nC, bool)
                    rows = ad.loc[d]
                    flag[cell[rows][alerts[nm][rows]]] = True
                    flag[scr.curve.nms_order(sc[int(d)], ctx.clean[d] & np.isfinite(sc[int(d)]), ctx.R, N_ZONES)] = True
                    hit = (np.asarray(ndimage.maximum(ctx.R.to2d(ctx.R.dilate(flag, 1)), lab, np.arange(1, n + 1))) > 0).sum()
                    asys.append((d, n, int(hit)))
                zs = pd.DataFrame(asys, columns=["t0", "n", "hit"])
                cov[nm] = {"zones": zb, "system": zs}
            R["coverage"] = {nm: {"zones40": round(v["zones"]["hit"].sum() / max(v["zones"]["n"].sum(), 1), 4),
                                  "system": round(v["system"]["hit"].sum() / max(v["system"]["n"].sum(), 1), 4),
                                  "events": int(v["zones"]["n"].sum())} for nm, v in cov.items()}
            # ---- paired day bootstrap vs v5U
            rng = np.random.default_rng(11)
            day_rows = pd.Series(np.arange(len(t0))).groupby(t0).apply(lambda s: s.to_numpy())
            day_index = {int(d): i for i, d in enumerate(day_rows.index)}
            zb_by = {nm: v["zones"].set_index("t0").reindex(day_rows.index).fillna(0) for nm, v in cov.items()}
            sy_by = {nm: v["system"].set_index("t0").reindex(day_rows.index).fillna(0) for nm, v in cov.items()}
            fp_budget_day = ops["v5U"]["fp"] / nd
            others = [nm for nm in cands if nm != "v5U"]
            B = {nm: {kk: [] for kk in ("d_pr_new7", "d_rec5_new7", "d_cov_zones40", "d_cov_system", "d_pr_all", "d_tp_at_fp")} for nm in others}
            for _ in range(REPS):
                pick = rng.integers(0, nd, nd)
                rows = np.concatenate(day_rows.iloc[pick].to_list())
                yy, mm7 = y[rows], cl7[rows]
                pb = cands["v5U"]["eval"]["p"][rows]
                base = {"pr_new": ap(yy[mm7], pb[mm7]), "pr_all": ap(yy, pb), "tp": tp_at_fp(yy, pb, fp_budget_day * nd)}
                o = np.argsort(-pb[mm7], kind="stable")
                n5 = int(mm7.sum() * 0.05)
                base["rec5"] = yy[mm7][o[:n5]].sum() / max(yy[mm7].sum(), 1)
                zi = day_rows.index[pick]
                zb0 = zb_by["v5U"].loc[zi]
                sb0 = sy_by["v5U"].loc[zi]
                for nm in others:
                    pc = cands[nm]["eval"]["p"][rows]
                    B[nm]["d_pr_new7"].append(ap(yy[mm7], pc[mm7]) - base["pr_new"])
                    o = np.argsort(-pc[mm7], kind="stable")
                    B[nm]["d_rec5_new7"].append(yy[mm7][o[:n5]].sum() / max(yy[mm7].sum(), 1) - base["rec5"])
                    B[nm]["d_pr_all"].append(ap(yy, pc) - base["pr_all"])
                    B[nm]["d_tp_at_fp"].append(tp_at_fp(yy, pc, fp_budget_day * nd) - base["tp"])
                    z = zb_by[nm].loc[zi]
                    s_ = sy_by[nm].loc[zi]
                    B[nm]["d_cov_zones40"].append(z["hit"].sum() / max(z["n"].sum(), 1) - zb0["hit"].sum() / max(zb0["n"].sum(), 1))
                    B[nm]["d_cov_system"].append(s_["hit"].sum() / max(s_["n"].sum(), 1) - sb0["hit"].sum() / max(sb0["n"].sum(), 1))
            R["vs_v5U"] = {}
            for nm in others:
                pc = cands[nm]["eval"]["p"]
                point = {"d_pr_new7": R["new7"][nm]["pr_auc"] - R["new7"]["v5U"]["pr_auc"],
                         "d_rec5_new7": R["new7"][nm]["top5"]["recall"] - R["new7"]["v5U"]["top5"]["recall"],
                         "d_cov_zones40": R["coverage"][nm]["zones40"] - R["coverage"]["v5U"]["zones40"],
                         "d_cov_system": R["coverage"][nm]["system"] - R["coverage"]["v5U"]["system"],
                         "d_pr_all": round(float(ap(y, pc) - ap(y, cands["v5U"]["eval"]["p"])), 4),
                         "d_tp_at_fp": tp_at_fp(y, pc, ops["v5U"]["fp"]) - tp_at_fp(y, cands["v5U"]["eval"]["p"], ops["v5U"]["fp"])}
                R["vs_v5U"][nm] = {kk: {"point": round(float(point[kk]), 4), "lo": round(float(np.percentile(v, 2.5)), 4),
                                        "hi": round(float(np.percentile(v, 97.5)), 4)} for kk, v in B[nm].items()}
            res[f"{fold}_{h}"] = R
            line = "; ".join(f"{nm}: PRnew {R['new7'][nm]['pr_auc']} top5 {R['new7'][nm]['top5']['recall']} zones {R['coverage'][nm]['zones40']} "
                             f"sys {R['coverage'][nm]['system']} PRall {ops[nm]['pr_auc_all']}" for nm in cands)
            print(f"[newfire] {fold} {h} ({time.time() - t_start:.0f}s) clim PRnew {R['new7']['clim']['pr_auc']} | {line}", flush=True)
            OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
