"""Grid 0.1° v8 LR — long-range (sub-seasonal to seasonal) fire outlook, FireCastNet-style (arXiv 2502.01550). Local CPU.

Target: fire (LU label) in the cell during the 8-day BLOCK j after the as-of day t0, i.e. days t0+8(j-1)+1 .. t0+8j,
for leads j in LEADS (8 days ... ~6 months). One LightGBM per lead and fold. Inputs are only what is known at t0:
    the A_new state features of script 15 at t0 (fire history, weather / drought state, soil, MODIS, wind, ENSO 'oni_*',
    regional activity), calendar + LOYO climatology at the block centre (make_X with lead = 8j - 4),
    block climatology W_clim_block = 1 - prod(1 - clim_ff) over the 8 block days (LOYO), scheduled VIIRS sensor count.
    No weather forecast (none exists at these leads).
Periods are defined by the TARGET block: a row belongs to period P when its whole block lies in P (train rows never see
a label after the train end; tune / eval blocks of fold A lie in 2022 / 2023, fold B in 2023 / 2024). t0 every STEP days.
Baselines: CLIM (W_clim_block, the seasonal cycle of the cell) and PERS (ff_rate_365d, the cell's recent fire rate).
Metrics on the eval year: PR-AUC exact cell and 3x3 (truth dilated to the 3x3 block), tier-A precision / recall
(isotonic + F1 threshold on the tune blocks), paired day bootstrap of LGB - CLIM, gain share by feature group.
Outputs: data/05_multimodal_fusion/g010/runs_lr/{fold}_j{j}.pkl (eval rows + scores), g010_longrange_lgb_{fold}.json
Ablation --drop enso: same run without the ENSO features (oni_*) -> runs_lr/{fold}_j{j}_noenso.pkl, json key 'leads_noenso'.
Run: PYTHONIOENCODING=utf-8 env/Scripts/python.exe ml_pipeline/06_grid010/54_g010_longrange_lgb.py --fold B [--leads 1,4] [--drop enso]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

os.environ["G010_LABEL"] = "lu"
HERE = Path(__file__).resolve().parent


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


scr = _mod("scr", "15_g010_v4_screen.py")
ev38 = _mod("ev38", "38_g010_v7_eval.py")
G = scr.ROOT / "data" / "05_multimodal_fusion" / "g010"
OUT = G / "runs_lr"
BLOCK = 8
LEADS = [1, 2, 4, 8, 12, 24]  # 8 days, 16 days, ~1 month, ~2 months, ~3 months, ~6 months
FOLDS = {"A": scr._FOLDS["A"], "B": scr._FOLDS["B"]}
STEP = 2
NEG_RATE, TUNE_RATE, WARM = 0.05, 0.102, 60
GROUPS_V4 = ["hist", "dist", "wind", "soil", "modis"]  # = A_new (tier A drops 'blk')
B33 = np.ones((1, 3, 3), bool)


def lead_name(j: int) -> str:
    return f"j{j} ({BLOCK * (j - 1) + 1}-{BLOCK * j} d)"


class LR:
    def __init__(self, ctx) -> None:
        self.ctx, self.S = ctx, ctx.S
        S = self.S
        self.nD, self.nC = ctx.nD, ctx.nC
        self.new = [n for g in GROUPS_V4 for n in scr.GROUPS[g]]
        self.names = S.feature_names() + self.new + ["W_clim_block", "nsens_block"]
        nsens = np.where(pd.DatetimeIndex(S.dates) < pd.Timestamp(scr.SENSOR2_START), 1.0, 2.0).astype(np.float32)
        self.nsens = np.concatenate([nsens, np.full(400, 2.0, np.float32)])
        y = np.asarray(S.y_fire, dtype=np.int8)
        self.cs = np.vstack([np.zeros((1, self.nC), np.int32), np.cumsum(y, axis=0, dtype=np.int32)])  # cs[t] = sum y[:t]
        lv = np.asarray(S.label_valid, bool)
        self.cv = np.concatenate([[0], np.cumsum(~lv)])

    def block_label(self, t0, cell, j):
        a, b = t0 + BLOCK * (j - 1) + 1, t0 + BLOCK * j + 1  # days a..b-1
        return ((self.cs[b, cell] - self.cs[a, cell]) > 0).astype(np.int8)

    def t0_range(self, win, j, step):
        """t0 whose whole target block lies in win, every `step` days, labels valid on every block day"""
        S = self.S
        a, b = S.date_index(win[0]), min(S.date_index(win[1]), self.nD - 1)
        t = np.arange(max(a - BLOCK * (j - 1) - 1, WARM), b - BLOCK * j + 1)
        t = t[::step]
        ok = (self.cv[t + BLOCK * j + 1] - self.cv[t + BLOCK * (j - 1) + 1]) == 0
        return t[ok]

    def sample(self, win, j, rate, seed):
        rng = np.random.default_rng(seed)
        ts = self.t0_range(win, j, STEP)
        TT = np.repeat(ts, self.nC)
        CC = np.tile(np.arange(self.nC), len(ts))
        y = self.block_label(TT, CC, j)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        neg = rng.choice(neg, size=int(round(len(neg) * rate)), replace=False)
        idx = np.sort(np.concatenate([pos, neg]))
        w = np.where(y[idx] == 1, 1.0, 1.0 / rate)
        return {"t0": TT[idx], "cell": CC[idx], "y": y[idx], "w": w}

    def grid(self, win, j):
        ts = self.t0_range(win, j, STEP)
        TT, CC = np.repeat(ts, self.nC), np.tile(np.arange(self.nC), len(ts))
        return {"t0": TT, "cell": CC, "y": self.block_label(TT, CC, j)}

    def X(self, d, j):
        S, ctx = self.S, self.ctx
        out = np.empty((len(d["t0"]), len(self.names)), np.float32)
        for i in range(0, len(out), 200_000):
            s = slice(i, i + 200_000)
            t0, c = d["t0"][s].astype(np.int64), d["cell"][s].astype(np.int64)
            wc = np.ones(len(t0))
            ns = np.zeros(len(t0), np.float32)
            for dd in range(BLOCK * (j - 1) + 1, BLOCK * j + 1):
                wc *= 1 - scr.clim_ff_at(S, t0 + dd, c)
                ns += self.nsens[t0 + dd]
            blocks = [S.make_X(t0, c, np.full(len(t0), BLOCK * j - BLOCK // 2), use_loyo=True),
                      np.column_stack([ctx.v4[n][t0, c] for n in self.new]).astype(np.float32),
                      np.column_stack([1 - wc, ns / BLOCK]).astype(np.float32)]
            out[s] = np.hstack(blocks)
        return out


def group_of(n: str) -> str:
    if n.startswith("oni"):
        return "ENSO"
    if n == "nsens_block":
        return "sensors"
    if n in ("W_clim_block", "d_season_ramp", "d_season_ratio_log", "d_fwi_season_ramp", "r_reg_clim_ff_T", "r_cell_vs_reg_clim", "lead_days") \
            or n.startswith(("T_", "t0_clim")):
        return "climatology / calendar"
    if n.startswith("s_"):
        return "static"
    if n.startswith("r_"):
        return "regional state"
    if any(k in n for k in ("ff_", "_ff", "ff7", "vall", "modis_", "agro", "wild", "anyf", "frp", "ep_", "dist_", "upw", "upcos", "n_viirs",
                            "n_modis", "nb_below", "days_since_ff", "days_since_anyf", "persist")):
        return "fire history"
    return "weather / drought / vegetation state"


def dil(R, t0, cell, v):
    days, day = np.unique(t0, return_inverse=True)
    r = np.zeros((len(days), *R.shape), bool)
    r[day, R.i[cell], R.j[cell]] = v
    return ndimage.binary_dilation(r, structure=B33)[day, R.i[cell], R.j[cell]], day


def run(fold: str, j: int, L: LR, log, drop: str = "") -> dict:
    import lightgbm as lgb

    t_j = time.time()
    F = FOLDS[fold]
    keep = [i for i, n in enumerate(L.names) if not (drop == "enso" and n.startswith("oni"))]
    names = [L.names[i] for i in keep]
    tr = L.sample(F["train"], j, NEG_RATE, 1)
    va = L.sample(F["tune"], j, TUNE_RATE, 2)
    Xtr, Xva = L.X(tr, j)[:, keep], L.X(va, j)[:, keep]
    params = dict(scr.CORE_CONFIGS["regularised"], learning_rate=0.05, num_threads=int(os.environ.get("LR_THREADS", "6")), verbose=-1)
    dtr = lgb.Dataset(Xtr, label=tr["y"], weight=tr["w"], feature_name=names, free_raw_data=True)
    dva = lgb.Dataset(Xva, label=va["y"], weight=va["w"], feature_name=names, reference=dtr, free_raw_data=True)
    bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])  # AP only: tune logloss drifts with the yearly fire level
    del dtr, dva, Xtr
    log(f"{fold} {lead_name(j)}: train rows {len(tr['y']):,} (pos {int(tr['y'].sum()):,}), {bst.best_iteration} rounds ({time.time() - t_j:.0f}s)")
    iw, ic = L.names.index("W_clim_block"), L.names.index("ff_rate_365d")
    res = {"rounds": int(bst.best_iteration), "train_rows": int(len(tr["y"])), "train_pos": int(tr["y"].sum())}
    parts = {}
    for part in ("tune", "eval"):
        r = L.grid(F[part], j)
        Xp = L.X(r, j)
        r["p_lgb"] = bst.predict(Xp[:, keep], num_iteration=bst.best_iteration).astype(np.float32)
        r["p_clim"], r["p_pers"] = Xp[:, iw].copy(), Xp[:, ic].copy()
        r["oni"] = Xp[:, L.names.index("oni_asof")].copy()
        parts[part] = r
    tu, ev = parts["tune"], parts["eval"]
    y3, day = dil(L.ctx.R, ev["t0"], ev["cell"], ev["y"] > 0)
    M = {}
    for nm in ("lgb", "clim", "pers"):
        ptu, pev = tu[f"p_{nm}"].astype(np.float64), ev[f"p_{nm}"].astype(np.float64)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(ptu, tu["y"])
        th = scr.best_f1_threshold(tu["y"], iso.predict(ptu))
        al = iso.predict(pev) >= th
        a3, _ = dil(L.ctx.R, ev["t0"], ev["cell"], al)
        y = ev["y"] > 0
        P, Rc = float(y[al].mean()) if al.any() else 0.0, float(al[y].mean())
        P3, R3 = float(y3[al].mean()) if al.any() else 0.0, float(a3[y].mean())
        M[nm] = {"pr_auc": round(float(ap(y, pev)), 4), "pr_auc_3x3": round(float(ap(y3, pev)), 4), "precision": round(P, 4), "recall": round(Rc, 4),
                 "precision_3x3": round(P3, 4), "recall_3x3": round(R3, 4), "alerts_day": round(float(al.sum() / len(np.unique(ev["t0"]))), 1),
                 "tune_pr_auc": round(float(ap(tu["y"], ptu)), 4)}
    # paired day bootstrap of LGB - CLIM and LGB - PERS, exact and 3x3
    rng = np.random.default_rng(7)
    nd = int(day.max()) + 1
    Wb = [np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64) for _ in range(200)]
    one = np.ones(nd)
    bo = {}
    for rule, truth in (("exact", ev["y"]), ("3x3", y3.astype(np.int8))):
        srt = {nm: ev38.Sorted(ev[f"p_{nm}"].astype(np.float64), truth, day) for nm in ("lgb", "clim", "pers")}
        val = {nm: np.array([s.ap(w) for w in Wb]) for nm, s in srt.items()}
        for b_ in ("clim", "pers"):
            bo[f"lgb-{b_}_{rule}"] = {"point": round(srt["lgb"].ap(one) - srt[b_].ap(one), 4),
                                      "lo": round(float(np.percentile(val["lgb"] - val[b_], 2.5)), 4),
                                      "hi": round(float(np.percentile(val["lgb"] - val[b_], 97.5)), 4)}
    imp = bst.feature_importance("gain")
    gs = {}
    for n, g in zip(names, imp):
        gs[group_of(n)] = gs.get(group_of(n), 0.0) + float(g)
    tot = sum(gs.values())
    res.update({"metrics": M, "boot": bo, "base_rate_eval": round(float(ev["y"].mean()), 4), "base_rate_eval_3x3": round(float(y3.mean()), 4),
                "eval_days": nd, "eval_rows": int(len(ev["y"])),
                "gain_share": {k: round(v / tot, 4) for k, v in sorted(gs.items(), key=lambda x: -x[1])},
                "top_features": [[n, round(float(g / imp.sum()), 4)] for n, g in sorted(zip(names, imp), key=lambda x: -x[1])[:15]],
                "elapsed_s": round(time.time() - t_j)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{fold}_j{j}{'_no' + drop if drop else ''}.pkl").write_bytes(pickle.dumps({k: {q: v for q, v in parts[k].items()} for k in parts}))
    log(f"{fold} {lead_name(j)}: base {res['base_rate_eval']} | PR lgb {M['lgb']['pr_auc']} clim {M['clim']['pr_auc']} pers {M['pers']['pr_auc']} | "
        f"3x3 lgb {M['lgb']['pr_auc_3x3']} clim {M['clim']['pr_auc_3x3']} | lgb-clim {bo['lgb-clim_exact']} | ENSO gain {res['gain_share'].get('ENSO', 0)} "
        f"({res['elapsed_s']}s)")
    return res


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--fold", default="B")
    a.add_argument("--leads", default=",".join(map(str, LEADS)))
    a.add_argument("--drop", default="", choices=["", "enso"])
    args = a.parse_args()
    t_all = time.time()
    log = lambda m: print(f"[lr {time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    ctx = scr.Ctx()
    L = LR(ctx)
    log(f"ctx loaded, {len(L.names)} features ({time.time() - t_all:.0f}s)")
    outp = G / f"g010_longrange_lgb_{args.fold}.json"
    res = json.loads(outp.read_text(encoding="utf-8")) if outp.is_file() else {"note": __doc__.split("\n")[0], "fold": args.fold, "leads": {}}
    key = "leads" + (f"_no{args.drop}" if args.drop else "")
    res.setdefault(key, {})
    for j in [int(x) for x in args.leads.split(",")]:
        res[key][str(j)] = run(args.fold, j, L, log, args.drop)
        outp.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"-> {outp.name} ({time.time() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
