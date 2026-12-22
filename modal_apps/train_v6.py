"""v6 Chặng C1/C2: thí nghiệm + (nếu thắng) huấn luyện phát hành trên tài khoản Modal HUẤN LUYỆN.

KHÔNG đổi profile mặc định. Mọi lệnh:  MODAL_PROFILE=ngocthaodn0109 modal run modal_apps/train_v6.py::<entrypoint>
    ::smoke                                   chạy thử rẻ (300 vòng, 15 % dòng, không test) — trần $0,105
    ::run --names X0_v5base,X1_alpha025 ...   thí nghiệm song song, 8 nhân/32 GiB preemptible, timeout 25 phút
    ::run --names X6_combo --cfg-json '{...}' thí nghiệm cấu hình tự do
    ::fetch                                   tải JSON + dự báo val về reports/v6/exp (test niêm phong: KHÔNG tải)
    ::fetch-sealed --names X0_v5base,...      chỉ sau khi đã chọn xong trên val
Volume dùng chung với v5: vnfire-v5 (kết quả ở /reports/v6/exp). Không đụng /models/v4, /models/v4_prev.

Chi phí: cost() giống train_v5.py. Sổ chi phí reports/v6/modal_cost_ledger.json: trước mỗi lần gửi cộng trần
(timeout × giá máy) của mọi job định gửi với chi phí đã ghi; nếu tổng > STOP_USD ($18) thì KHÔNG gửi.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOL_NAME = "vnfire-v5"
TZ = "Asia/Ho_Chi_Minh"
app = modal.App("vnfire-v6-train")
vol = modal.Volume.from_name(VOL_NAME)

RATE_CORE_S = 0.0000131
RATE_GIB_S = 0.00000222
STOP_USD = 18.0
LEDGER = ROOT / "reports" / "v6" / "modal_cost_ledger.json"
EXP_TIMEOUT, SMOKE_TIMEOUT, EVAL_TIMEOUT, REL_TIMEOUT = 25 * 60, 10 * 60, 3600, 90 * 60

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==2.4.6", "pandas==3.1.2", "pyarrow==26.0.1", "scipy==1.17.1", "scikit-learn==1.9.1", "lightgbm==4.7.0",
        "joblib==1.6.0", "matplotlib>=3.8", "pyyaml==6.0.5", "requests==2.34.2",
    )
    .env({"VNFIRE_ROOT": "/root", "VNFIRE_DATA": "/vol/data", "VNFIRE_MODELS": "/vol/models/v6",
          "VNFIRE_REPORTS": "/vol/reports/v6/release", "PYTHONUNBUFFERED": "1", "TZ": TZ})
    .add_local_dir(str(ROOT / "configs"), "/root/configs")
    .add_local_python_source("vnfire")
)


def cost(cores: float, gib: float, seconds: float) -> float:
    return seconds * (cores * RATE_CORE_S + gib * RATE_GIB_S)


def _tz() -> None:
    os.environ["TZ"] = TZ
    time.tzset()


@app.function(image=image, volumes={"/vol": vol}, cpu=8.0, memory=32768, timeout=EXP_TIMEOUT)
def experiment(name: str, cfg_json: str = "", quick: bool = False, with_test: bool = True) -> dict:
    _tz()
    vol.reload()
    t = time.time()
    from vnfire.models import experiments_v6 as e

    out = Path("/vol/reports/v6/exp" + ("_quick" if quick else ""))
    cfg = json.loads(cfg_json) if cfg_json else None

    res = e.run_one(name, out, cfg=cfg, quick=quick, with_test=with_test)
    vol.commit()
    return {"name": name, "elapsed_s": round(time.time() - t), "_cost_usd": round(cost(8, 32, time.time() - t), 3),
            "best_iteration": res["best_iteration"], "val_pr_auc": res["val_glob"]["pr_auc"],
            "val_top5": res["val_glob"]["recall_top5"]}


@app.function(image=image, volumes={"/vol": vol}, cpu=8.0, memory=32768, timeout=SMOKE_TIMEOUT)
def smoke_fn() -> dict:
    _tz()
    vol.reload()
    t = time.time()
    from vnfire.models import experiments_v6 as e

    cfg = {"features": "v5", "alpha": 0.5, "extra": ["regseason", "extreme", "nwprmse"], "inj": "region", "subset": "all"}
    res = e.run_one("SMOKE_all", Path("/vol/reports/v6/exp_quick"), cfg=cfg, quick=True, with_test=False)
    vol.commit()
    return {"elapsed_s": round(time.time() - t), "_cost_usd": round(cost(8, 32, time.time() - t), 3),
            "val": res["val_glob"]["pr_auc"], "n_features": res["n_features"]}


@app.function(image=image, volumes={"/vol": vol}, cpu=16.0, memory=65536, timeout=EVAL_TIMEOUT)
def lookup_fn(models_json: str, workers: int = 8, t_start: str = "", t_end: str = "", out_sub: str = "lookup") -> dict:
    """Chặng D: hindcast strict lead 1–3 cho mọi ô × ngày (fire_core), float16. Ghi /tmp rồi chép vào volume."""
    os.environ["OMP_NUM_THREADS"] = "2"  # 8 tiến trình × 2 luồng LightGBM (đặt TRƯỚC khi nạp lightgbm)
    _tz()
    vol.reload()
    t = time.time()
    import shutil

    from vnfire.eval.lookup_v6 import precompute

    tmp = Path("/tmp/lookup")
    tmp.mkdir(parents=True, exist_ok=True)
    kw = {"t_start": t_start} if t_start else {}
    meta = precompute({k: Path(v) for k, v in json.loads(models_json).items()}, tmp, workers=workers,
                      t_end=t_end or None, **kw)
    dst = Path(f"/vol/reports/v6/{out_sub}")
    dst.mkdir(parents=True, exist_ok=True)
    for f in tmp.iterdir():
        shutil.copy(f, dst / f.name)
    vol.commit()
    return {"elapsed_s": round(time.time() - t), "_cost_usd": round(cost(16, 64, time.time() - t), 3),
            "n_days": meta["n_days"], "t_start": meta["t_start"], "t_end": meta["t_end"]}


# ------------------------------------------------------------------------------------------------ máy cục bộ
def _ledger() -> dict:
    if LEDGER.is_file():
        return json.loads(LEDGER.read_text(encoding="utf-8"))
    return {"profile": "ngocthaodn0109", "stop_usd": STOP_USD, "jobs": []}


def _save(led: dict) -> None:
    led["spent_usd"] = round(sum(j.get("actual_usd") or 0 for j in led["jobs"]), 3)
    led["committed_max_usd"] = round(sum(j["actual_usd"] if j.get("actual_usd") is not None else j["max_usd"]
                                         for j in led["jobs"]), 3)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(led, ensure_ascii=False, indent=1), encoding="utf-8")


def _gate(planned: list[tuple[str, float]]) -> dict:
    assert os.environ.get("MODAL_PROFILE") == "ngocthaodn0109", "phải chạy với MODAL_PROFILE=ngocthaodn0109"
    led = _ledger()
    _save(led)
    new_max = sum(m for _, m in planned)
    tot = led["committed_max_usd"] + new_max
    print(f"[chi phí] đã ghi ${led['committed_max_usd']:.3f} + trần lần này ${new_max:.3f} = ${tot:.3f} "
          f"(ngưỡng dừng ${STOP_USD})", flush=True)
    if tot > STOP_USD:
        raise SystemExit("DỪNG: vượt ngưỡng chi phí, không gửi job")
    for n, m in planned:
        led["jobs"].append({"name": n, "max_usd": round(m, 3), "actual_usd": None, "sent_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    _save(led)
    return led


def _record(led: dict, name: str, actual: float | None, note: str = "") -> None:
    led.clear()
    led.update(_ledger())  # đọc lại từ đĩa: nhiều tiến trình `modal run` có thể chạy song song
    for j in reversed(led["jobs"]):
        if j["name"] == name and j["actual_usd"] is None:
            j["actual_usd"] = actual
            j["note"] = note
            break
    _save(led)


@app.local_entrypoint()
def smoke() -> None:
    m = cost(8, 32, SMOKE_TIMEOUT)
    led = _gate([("SMOKE_all", m)])
    try:
        r = smoke_fn.remote()
        print(r)
        _record(led, "SMOKE_all", r["_cost_usd"])
    except Exception as exc:  # noqa: BLE001
        _record(led, "SMOKE_all", m, f"lỗi: {str(exc)[:200]} (ghi trần)")
        raise


@app.local_entrypoint()
def run(names: str, cfg_json: str = "", with_test: bool = True) -> None:
    todo = [n for n in names.split(",") if n]
    m = cost(8, 32, EXP_TIMEOUT)
    led = _gate([(n, m) for n in todo])
    args = [(n, cfg_json, False, with_test) for n in todo]
    for n, r in zip(todo, experiment.starmap(args, return_exceptions=True)):
        if isinstance(r, Exception):
            # job lỗi/timeout: ghi trần (an toàn) — Modal tính tiền tới lúc dừng
            _record(led, n, m, f"lỗi/timeout: {str(r)[:200]} (ghi trần)")
            print(f"  LỖI {n}: {str(r)[:300]}", flush=True)
            continue
        _record(led, n, r["_cost_usd"])
        print(f"  {r}", flush=True)
    led = _ledger()
    print(f"[chi phí] thực tế cộng dồn ${led['spent_usd']:.3f} · đã cam kết ${led['committed_max_usd']:.3f}")


def _get(rel: str, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dst, "wb") as f:
        for chunk in vol.read_file(rel):
            f.write(chunk)
            n += len(chunk)
    return n


@app.local_entrypoint()
def fetch(quick: bool = False) -> None:
    sub = "reports/v6/exp" + ("_quick" if quick else "")
    for e in vol.listdir(f"/{sub}"):
        rel = e.path.lstrip("/")
        if rel.endswith("_test_sealed.npz"):
            continue  # niêm phong
        if rel.endswith((".json", "_val.npz", ".txt")):
            n = _get(rel, ROOT / rel)
            print(f"  {rel} ({n / 1e6:,.1f} MB)")


@app.local_entrypoint()
def fetch_sealed(names: str) -> None:
    for n in [x for x in names.split(",") if x]:
        rel = f"reports/v6/exp/{n}_test_sealed.npz"
        print(f"  {rel} ({_get(rel, ROOT / rel) / 1e6:,.1f} MB)")


@app.local_entrypoint()
def lookup(models_json: str = '{"v42": "/vol/models/v4_2", "v50": "/vol/models/v4"}', t_start: str = "",
           t_end: str = "", out_sub: str = "lookup", max_s: int = EVAL_TIMEOUT) -> None:
    m = cost(16, 64, max_s)
    tag = "LOOKUP" if out_sub == "lookup" else f"LOOKUP_{out_sub}"
    led = _gate([(tag, m)])
    try:
        r = lookup_fn.with_options(timeout=max_s).remote(models_json, 8, t_start, t_end, out_sub)
        print(r)
        _record(led, tag, r["_cost_usd"])
    except Exception as exc:  # noqa: BLE001
        _record(led, tag, m, f"lỗi/timeout: {str(exc)[:200]} (ghi trần)")
        raise


@app.local_entrypoint()
def fetch_lookup(dst: str = "data/v4/lookup") -> None:
    for e in vol.listdir("/reports/v6/lookup"):
        rel = e.path.lstrip("/")
        print(f"  {rel} ({_get(rel, ROOT / dst / Path(rel).name) / 1e6:,.1f} MB)")
