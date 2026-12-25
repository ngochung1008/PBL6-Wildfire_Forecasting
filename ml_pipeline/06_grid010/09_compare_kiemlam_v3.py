"""Grid 0.1° — v3 (WBNnR) vs the Kiểm lâm fire-danger warning (v2.pcccr.vn) on the real Test, at EQUAL alert area.

v2.pcccr.vn is a JavaScript app without API / downloadable history (docs/v4/HANDOFF_MODEL_V5.md), so — as in
scripts/compare_kiemlam.py (vnfire v4/v5) — the official method is reproduced: modified Nesterov index P
(QĐ 127/2000/QĐ-BNN-KL), danger levels I < 1000 < II < 2500 < III < 5000 < IV < 10000 < V, warning = forest cells at
level ≥ III (also ≥ IV, V), P read on the as-of day t0 (same information as the model).
For every level and day: Kiểm lâm warns k cells → v3 warns exactly its k highest-risk cells → compare fires caught.
Rows/labels = v3 final Test rows (window labels 24h/48h/72h, fire on any day t0+1..t0+k). Local CPU, no training.
Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/09_compare_kiemlam_v3.py
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.features.fwi import nesterov_class  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402

RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v3_vs_kiemlam.json"
V4_REF = ROOT / "reports" / "v5" / "release" / "compare_kiemlam.json"
WINDOWS = ("24h", "48h", "72h")
LEVELS = ((3, "≥ cấp III"), (4, "≥ cấp IV"), (5, "cấp V"))


def score(a: np.ndarray, y: np.ndarray, n_days: int) -> dict:
    tp = int((a & y).sum())
    prec, rec = tp / max(int(a.sum()), 1), tp / max(int(y.sum()), 1)
    return {"o_canh_bao_moi_ngay": round(float(a.sum()) / n_days, 1), "km2_moi_ngay": round(float(a.sum()) / n_days * 123),
            "bat_duoc": tp, "recall": round(rec, 3), "precision": round(prec, 3), "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 3)}


def main() -> None:
    store = FeatureStore(mmap=True)
    forest_cell = store.grid["is_forest_eligible"].to_numpy(dtype=bool)
    out: dict = {"method": "Nesterov P tại t0 (QĐ 127/2000), ô rừng; v3 = WBNnR, cùng số ô/ngày", "windows": {}}
    for h in WINDOWS:
        r = pickle.loads((RUNS / f"WBNnR_F_{h}.pkl").read_bytes())
        e, tu = r["parts"]["eval"], r["parts"]["tune"]
        t0, cell = e["t0"].astype(np.int64), e["cell"].astype(np.int64)
        y, p = e["y"].astype(bool), e["p"].astype(np.float64)
        P = np.expm1(np.asarray(store.F["nesterov_log"][t0, cell], dtype=np.float64))
        cls = nesterov_class(P)
        forest = forest_cell[cell]
        n_days = len(np.unique(t0))
        rank = pd.DataFrame({"t0": t0, "p": p}).groupby("t0")["p"].rank(ascending=False, method="first").to_numpy()
        W = {"o_ngay_chay": int(y.sum()), "so_ngay": n_days, "levels": {}}
        for lvl, name in LEVELS:
            kl = forest & (cls >= lvl)
            k_day = pd.Series(kl).groupby(t0).transform("sum").to_numpy()
            a, b = score(kl, y, n_days), score(rank <= k_day, y, n_days)
            k_need = int(np.ceil(np.quantile(rank[y], a["recall"]))) if a["recall"] > 0 else 0
            W["levels"][name] = {"kiem_lam": a, "v3_cung_dien_tich": b, "v3_bat_gap": round(b["bat_duoc"] / max(a["bat_duoc"], 1), 2),
                                 "v3_bat_bang_KL_chi_can_o_moi_ngay": k_need,
                                 "ty_le_dien_tich_can": round(k_need / max(a["o_canh_bao_moi_ngay"], 1e-9), 3)}
            print(h, name, W["levels"][name], flush=True)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(tu["p"], tu["y"])
        th = best_f1_threshold(tu["y"], iso.predict(tu["p"]))
        W["v3_nguong_F1"] = score(iso.predict(p) >= th, y, n_days)
        out["windows"][h] = W
    if V4_REF.is_file():
        out["v5_ref_24h"] = json.loads(V4_REF.read_text(encoding="utf-8"))["rows"]
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()
