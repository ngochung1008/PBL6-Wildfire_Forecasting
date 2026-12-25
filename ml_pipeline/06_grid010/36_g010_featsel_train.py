"""Grid 0.1° v7 — LightGBM members of v5U (U-cond, U-2018) retrained with REDUCED feature sets / extra data. Local CPU.

Feature sets (same trainer 15_g010_v4_screen.py, same settings as v5U; FS0 = v5U itself, already in runs_v4screen*_lu):
  fs1   drop the MODIS vegetation / LST group (ndvi, evi, ndmi, lst, *_anom, *_chg32, vi_age, lst_age) and the 15 features
        with zero gain in all 6 production models (34_g010_v5u_error_review.py)
  fs2   fs1 + drop ENSO (oni_asof, oni_trend3m)
  ob    + observability / burned-area features of 37_g010_obs_burn_features.py (as-of, causal); combined as fs0ob / fs1ob ...
Names: A_<fs>+cond_<h> / A_<fs>+y18_<h>, e.g. A_fs1+cond_24h, A_fs0ob+y18_72h.
Columns are dropped inside LightGBM's Dataset / predict (the trainer still builds the full matrix), so the trainer is unchanged.
Output: data/05_multimodal_fusion/g010/runs_fs{_foldA}_lu/<name>.pkl
Run: V4SCREEN_FOLD=A G010_LABEL=lu PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/36_g010_featsel_train.py \
        --runs A_fs1+cond_24h,... --threads 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("G010_LABEL", "lu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


scr = _mod("scr", "15_g010_v4_screen.py")
RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / ("runs_fs" + {"A": "_foldA", "F5": "_foldF5"}.get(scr.FOLD_ID, "") + "_lu")
scr.RUNS = RUNS
OBF = ROOT / "data" / "v5" / "cube" / "obsfeat_lu"
ZERO_GAIN = ["T_holiday_bridge", "s_road_dist_km", "nb1_modis_7d", "nb2_agro_7d", "nb2_ff_7d", "nb_below_ff_3d", "nwp_dry_run_end",
             "vi_age", "lst_age", "nb1_wild_30d", "wild_7d", "dry_days", "T_ram_thang_bay_window", "ep_len_last", "lead_days"]
ENSO = ["oni_asof", "oni_trend3m"]
DROP: set[str] = set()


def spec_of(name: str) -> dict:
    tier, fs, h = name.split("_")
    base = fs.split("+")[0]  # fs0 / fs1 / fs2 / fs0ob / fs1ob / fs2ob
    groups = ["hist", "dist", "wind", "soil"] + ([] if base.startswith(("fs1", "fs2")) else ["modis"]) + (["ob"] if base.endswith("ob") else [])
    drop = set()
    if base.startswith(("fs1", "fs2")):
        drop |= set(ZERO_GAIN)
    if base.startswith("fs2"):
        drop |= set(ENSO)
    return {"name": name, "tier": "A", "k": scr.K[h], "h": h, "groups": groups, "fcw": False, "cond": "+cond" in fs,
            "y18": "+y18" in fs, "hp": None, "seed": 0, "drop": sorted(drop)}


def patch_lightgbm(threads: int) -> None:
    import lightgbm as lgb

    keep_of: dict[int, np.ndarray] = {}
    d_init, b_pred, train = lgb.Dataset.__init__, lgb.Booster.predict, lgb.train

    def init(self, data, *a, feature_name="auto", **k):
        if DROP and isinstance(feature_name, list) and isinstance(data, np.ndarray):
            keep = np.array([n not in DROP for n in feature_name])
            keep_of[data.shape[1]] = keep
            data = data[:, keep]
            feature_name = [n for n, m in zip(feature_name, keep) if m]
        d_init(self, data, *a, feature_name=feature_name, **k)

    def pred(self, data, *a, **k):
        if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[1] in keep_of and data.shape[1] != self.num_feature():
            data = data[:, keep_of[data.shape[1]]]
        return b_pred(self, data, *a, **k)

    def tr(params, *a, **k):
        return train({**params, "num_threads": threads}, *a, **k)

    lgb.Dataset.__init__, lgb.Booster.predict, lgb.train = init, pred, tr


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True)
    a.add_argument("--threads", type=int, default=8)
    args = a.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    patch_lightgbm(args.threads)
    names = [x for x in args.runs.split(",") if x]
    if any("ob" in n.split("_")[1].split("+")[0] for n in names):
        meta = json.loads((OBF / "meta.json").read_text(encoding="utf-8"))
        scr.GROUPS["ob"] = meta["names"]
    ctx = scr.Ctx()
    if "ob" in scr.GROUPS:
        ctx.v4.update({n: np.load(OBF / f"{n}.npy", mmap_mode="r") for n in scr.GROUPS["ob"]})
    for n in names:
        p = RUNS / f"{n}.pkl"
        if p.is_file():
            print(f"[fs] cached {n}", flush=True)
            continue
        spec = spec_of(n)
        DROP.clear()
        DROP.update(spec["drop"])
        out = scr.run(spec, ctx)
        out["kept_names"] = [x for x in out["names"] if x not in DROP]
        out.pop("top_features", None)  # computed on the unfiltered name list by the trainer: misaligned, drop it
        p.write_bytes(pickle.dumps(out))
        print(f"[fs] saved {p.name} ({len(out['kept_names'])} features)", flush=True)


if __name__ == "__main__":
    main()
