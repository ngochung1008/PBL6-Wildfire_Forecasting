"""Run the production image pipeline (/api/v1/smoke/analyze) on real Pyronear val images."""
import io, json, sys, time, random
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from PIL import Image

ROOT = Path(sys.argv[1]); PARQ = Path(sys.argv[2]); OUT = Path(sys.argv[3]); N = int(sys.argv[4])
sys.path.insert(0, str(ROOT / "services" / "api")); sys.path.insert(0, str(ROOT))
from services.api.routers import forecast_routes as fr

t = pq.read_table(PARQ).to_pandas()
t["has_smoke"] = t["annotations"].fillna("").str.strip().str.len() > 0
random.seed(7)
pos = t[t.has_smoke].sample(N // 2, random_state=7); neg = t[~t.has_smoke].sample(N // 2, random_state=7)
rows = []
for _, r in list(pos.iterrows()) + list(neg.iterrows()):
    im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
    t0 = time.perf_counter(); res = fr._infer_smoke_on_pil(im)
    lvl, _, _ = fr._classify_smoke_alert(res["smoke_prob"], res["flame_prob"], res["forest_bg_fraction"], r["image_name"], res)
    rows.append(dict(name=r["image_name"], partner=r["partner"], truth=bool(r["has_smoke"]), yolo=res["yolo_best_conf"],
                     cascade=res["smoke_prob"], flame_rule=res["flame_prob"], forest_bg=res["forest_bg_fraction"],
                     alert=lvl, detected=bool(res["smoke_prob"] >= 0.38 or res["flame_prob"] >= 0.50),
                     ms=round((time.perf_counter() - t0) * 1000), engine=res["model_used"]))
import pandas as pd
d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
print("engine:", d.engine.iloc[0], "| images:", len(d), "| median ms:", int(d.ms.median()))
for name, pred in [("YOLO11s conf>=0.25", d.yolo >= 0.25), ("cascade>=thr(0.585)", d.cascade >= 0.585),
                   ("API smoke_detected (>=0.38 or flame>=0.5)", d.detected), ("API alert CRITICAL", d.alert == "CRITICAL"),
                   ("flame colour rule >=0.5", d.flame_rule >= 0.5)]:
    tp = int((pred & d.truth).sum()); fp = int((pred & ~d.truth).sum()); P = int(d.truth.sum()); Nn = int((~d.truth).sum())
    print(f"{name:45s} recall={tp/P:.3f} ({tp}/{P})  false_alarm={fp/Nn:.3f} ({fp}/{Nn})  precision={tp/max(tp+fp,1):.3f}")
print(d.groupby(["truth", "alert"]).size())
