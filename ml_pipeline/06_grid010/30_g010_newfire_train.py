"""Grid 0.1° — NEW-FIRE model, local CPU. Reuses the v4/v5 screening trainer (15_g010_v4_screen.py) unchanged.

Variants (per fold A/B, window 24/48/72h; label = LU; same LightGBM settings as v5):
  N_new+cond      'N' tier: rows = CLEAN cells only (no fire in their 3x3 during t0-6..t0), label = fire in the CELL itself
                  in t0+1..t0+k (not the 3x3 block label of the old tier B), features = v5 U-cond features
  N_new+ign+cond  same + the 18 ignition features of 29_g010_newfire_features.py
  A_new+ign+cond  the v5 main model (all cells) + ignition features   } mean of the two = 'L2 with ign',
  A_new+ign+y18   same, U-2018 variant                                } re-blended with the U-Net in 31_*
Output: data/05_multimodal_fusion/g010/runs_newfire{_foldA}_lu/<name>_<h>.pkl  (tune + eval predictions on the full grid
        of the tier's rows, as in the screening runs).
Run (one process per fold): V4SCREEN_FOLD=A PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/30_g010_newfire_train.py \
        --runs N_new+cond_24h,N_new+ign+cond_24h,...   (LightGBM uses 8 threads, as in the screening runs)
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
IGN = ROOT / "data" / "v5" / "cube" / "ignfeat_lu"
IGN_NAMES = json.loads((IGN / "meta.json").read_text(encoding="utf-8"))["names"]
scr.GROUPS["ign"] = IGN_NAMES
RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / ("runs_newfire" + {"A": "_foldA", "F5": "_foldF5"}.get(scr.FOLD_ID, "") + "_lu")
scr.RUNS = RUNS
BASE_GROUPS = ["hist", "dist", "wind", "soil", "modis"]  # = v5 'A_new' (blk only existed for the old block-label tier)


def spec_of(name: str) -> dict:
    tier, fs, h = name.split("_")
    return {"name": name, "tier": "B" if tier == "N" else "A", "k": scr.K[h], "h": h,
            "groups": BASE_GROUPS + (["ign"] if "+ign" in fs else []), "fcw": False,
            "cond": "+cond" in fs, "y18": "+y18" in fs, "hp": None, "seed": 0, "variant": tier}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True)
    args = a.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    ctx = scr.Ctx()
    ctx.v4.update({n: np.load(IGN / f"{n}.npy", mmap_mode="r") for n in IGN_NAMES})
    for n in [x for x in args.runs.split(",") if x]:
        p = RUNS / f"{n}.pkl"
        if p.is_file():
            print(f"[newfire] cached {n}", flush=True)
            continue
        spec = spec_of(n)
        if spec["variant"] == "N":  # clean rows ('B' tier sampling) but the CELL label of tier A
            ctx._lab[("B", spec["k"])] = ctx.labels("A", spec["k"])
        out = scr.run(spec, ctx)
        p.write_bytes(pickle.dumps(out))
        print(f"[newfire] saved {p.name}", flush=True)


if __name__ == "__main__":
    main()
