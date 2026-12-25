"""Huấn luyện QLoRA cho trợ lý VNFire trên Modal GPU — chạy tách rời, tắt máy được.

TÀI KHOẢN: luôn chạy trên profile huấn luyện, không đổi profile mặc định (PowerShell):
    $env:MODAL_PROFILE = "ngocthaodn0109"; $env:PYTHONUTF8 = "1"

    python modal_apps/train_chat_qlora.py estimate                          # ước tính, không chạm Modal, $0
    python -m modal run --detach modal_apps/train_chat_qlora.py --go --smoke  # chạy thử 12 bước (trần $0,25)
    python -m modal run --detach modal_apps/train_chat_qlora.py --go          # huấn luyện thật
    python -m modal run --detach modal_apps/train_chat_qlora.py --go --prompts reports/chat/phase3/job1.jsonl   # Giai đoạn 3
Lệnh in ra "ap-…" rồi thoát; tắt máy được ngay. Bật máy lại thì xem:
    python -m modal app list
    python -m modal app logs ap-XXXX --tail 200        (thêm -f để xem trực tiếp khi còn chạy)
    python modal_apps/train_chat_qlora.py status        # đọc status.json + sổ chi phí trên volume, không mở container
    python modal_apps/train_chat_qlora.py fetch         # tải adapter + log về models/chat/ và reports/chat/runs/
(`modal run` luôn mở app và dựng image trên Modal kể cả khi thiếu --go, nên ước tính/trạng thái/tải về dùng `python` thuần.)

Vì sao chỉ có MỘT hàm từ xa: `modal run --detach` chỉ giữ sống lời gọi hàm CUỐI CÙNG sau khi máy ngắt, nên tải mô hình, huấn
luyện, sinh câu để chấm đều nằm trong `train_fn`. Lưu ở volume `vnfire-chat`; checkpoint mỗi 20 bước. Container bị thu hồi hoặc
hết giờ thì lần chạy sau tự tiếp tục. Sổ chi phí `spend.json` trên volume cộng dồn mọi lần chạy và chặn cứng ở CAP_USD.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "chat" / "v1"
PROFILE = "ngocthaodn0109"
VOL = os.environ.get("VNFIRE_CHAT_VOL", "/vol")  # đổi được để thử ở máy
CAP_USD = 4.0        # trần cho CẢ huấn luyện + chấm (yêu cầu của người dùng)
TRAIN_CAP_USD = 2.5  # dừng êm ở đây; luồng canh (_watch) tắt hẳn container ở +0,06 → không vượt $2,60. trong đó phần huấn luyện dừng ở đây, chừa phần còn lại cho Giai đoạn 3
SMOKE_CAP_USD = 0.25
PHASE3_CAP_USD = 0.60    # trần riêng Giai đoạn 3 (người dùng duyệt 25/12/2026)
PHASE3_LEDGER0 = 1.2749  # sổ chi phí ngay trước Giai đoạn 3
TIMEOUT = 110 * 60   # đo thật: ~52 phút train + sinh val; tiền do sổ chi phí + _watch chặn, không dựa vào timeout
GPU, CPU, MEM_MIB = "A10", 2.0, 16384
# modal.com/pricing, xem 25/12/2026. Volume miễn phí tới 1 TiB.
RATE_GPU = {"A10": 0.000275, "L4": 0.000206}
RATE_S = RATE_GPU[GPU] + CPU * 0.0000131 + MEM_MIB / 1024 * 0.00000222
MODELS = {  # revision ghim cứng
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
}
# (token/giây khi huấn luyện, thấp–cao): 1.5b đo ngày 25/12/2026 trên A10 (10,1 s/bước ≈ 1.940 token/s); 3b chỉ là suy ra ~ 1/2
TOK_S = {"1.5b": (1850, 2050), "3b": (900, 1100)}

app = modal.App("vnfire-chat-train")
vol = modal.Volume.from_name("vnfire-chat", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.12.0", "transformers==5.20.2", "peft==0.22.0", "bitsandbytes==0.51.0", "accelerate==1.16.0", "huggingface_hub==2.3.0")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(str(ROOT / "modal_apps" / "chat_qlora_core.py"), "/root/chat_qlora_core.py")
)


def _key(sha: dict) -> str:
    """Mã bộ dữ liệu (đổi bất kỳ file nào → thư mục và run mới)."""
    return hashlib.sha256(json.dumps(sha, sort_keys=True).encode()).hexdigest()[:12]


class Spend:
    """Chi phí cộng dồn (giây container × đơn giá), ghi volume mỗi lần đọc cách nhau ≥ 30 s để sống sót qua thu hồi/timeout."""

    rate = RATE_S

    def __init__(self, path: Path, tag: str) -> None:
        self.p, self.t0 = path, time.time()
        self.d = json.loads(path.read_text()) if path.is_file() else {"runs": []}
        self.prev = sum(r["usd"] for r in self.d["runs"])
        self.me = {"tag": tag, "start": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "usd": 0.0}
        self.d["runs"].append(self.me)
        self.last = 0.0

    def __call__(self) -> float:
        u = (time.time() - self.t0 + 25) * RATE_S  # +25 s khởi động container
        if time.time() - self.last > 30:
            self.me["usd"], self.last = round(u, 4), time.time()
            self.p.write_text(json.dumps(self.d, indent=1))
        return self.prev + u


def _watch(sp: Spend, limit: float, every: float = 15.0) -> None:
    """Chặn cứng kể cả khi vòng lặp treo: quá `limit` thì ghi sổ và tắt container. Lần retry thấy sổ đã đầy nên không chạy nữa."""
    import threading

    def loop() -> None:
        while sp.prev + (time.time() - sp.t0 + 25) * RATE_S < limit:
            time.sleep(every)
        print(f"LUỒNG CANH TIỀN: đã tới ${limit:.2f}, tắt container.", flush=True)
        sp.last = 0
        sp()
        try:
            vol.commit()
        finally:
            os._exit(1)

    threading.Thread(target=loop, daemon=True).start()


@app.function(image=image, volumes={"/vol": vol}, gpu=GPU, cpu=CPU, memory=MEM_MIB, timeout=TIMEOUT, max_containers=1,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def train_fn(size: str, run: str, over: dict, smoke: bool, gen: bool, sha: dict) -> dict:
    import sys

    sys.path.insert(0, "/root")
    import chat_qlora_core as core
    from huggingface_hub import snapshot_download

    vol.reload()
    sp = Spend(Path(f"{VOL}/spend.json"), run)
    cap = min(CAP_USD, sp.prev + SMOKE_CAP_USD) if smoke else TRAIN_CAP_USD
    if sp() >= cap:
        print(f"Đã tiêu ${sp.prev:.2f} ≥ trần ${cap:.2f}: không chạy.")
        return {"status": "refused_budget", "spent_usd": sp.prev}
    _watch(sp, cap + 0.06)
    vol.commit()
    data = Path(f"{VOL}/data/{_key(sha)}")
    for k, h in sha.items():  # đúng bộ dữ liệu đã duyệt
        f = data / ("tools.json" if k == "tools" else f"{k}.jsonl")
        got = hashlib.sha256(f.read_bytes()).hexdigest()
        assert got == h, f"{f.name} khác bản đã duyệt"
    repo, rev = MODELS[size]
    mdir = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"])
    vol.commit()
    print(f"[{run}] {repo}@{rev[:8]} sẵn sàng sau {time.time() - sp.t0:.0f}s; trần ${cap:.2f}, đã tiêu trước đó ${sp.prev:.2f}")
    cfg = core.Cfg(model_dir=mdir, data_dir=str(data), out_dir=f"{VOL}/runs/{run}", **over)
    r = core.train(cfg, commit=vol.commit, spent=sp, cap_usd=cap)
    sp.last = 0
    sp()
    vol.commit()
    if gen and r["status"] == "done":  # sinh trên VAL để chọn mô hình; test chỉ mở ở Giai đoạn 3
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer

        torch.cuda.empty_cache()
        tok = AutoTokenizer.from_pretrained(mdir)
        rows, tools = core.load_rows(data / "val.jsonl"), json.loads((data / "tools.json").read_text())
        m = PeftModel.from_pretrained(core.load_base(mdir, True), f"{VOL}/runs/{run}/final/adapter")
        out = core.generate(m, tok, rows, tools)
        Path(f"{VOL}/runs/{run}/gen_val_lora.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    sp.last = 0
    r["spent_total_usd"] = round(sp(), 3)
    vol.commit()
    print(json.dumps({k: r.get(k) for k in ("status", "step", "total_steps", "best", "peak_gpu_gb", "spent_total_usd")}, ensure_ascii=False))
    return r


@app.function(image=image, volumes={"/vol": vol}, gpu=GPU, cpu=CPU, memory=MEM_MIB, timeout=25 * 60, max_containers=1)
def eval_fn(size: str, run: str, name: str, psha: str, sha: dict) -> dict:
    """Giai đoạn 3: sinh cho mọi prompt trong eval/<name>.jsonl; mục có `model` thì chỉ mô hình đó. W và W + ΔW cùng container, greedy, 4-bit."""
    import sys

    sys.path.insert(0, "/root")
    import chat_qlora_core as core
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer

    vol.reload()
    sp = Spend(Path(f"{VOL}/spend.json"), f"eval-{name}")
    limit = min(CAP_USD, PHASE3_LEDGER0 + PHASE3_CAP_USD - 0.04)  # 0,04: sổ ghi thấp hơn hoá đơn ~2 % + một nhịp canh
    if sp() + 0.05 > limit:
        print(f"Đã tiêu ${sp.prev:.3f}, trần Giai đoạn 3 là ${limit:.3f}: không chạy.")
        return {"status": "refused_budget", "spent_usd": sp.prev}
    _watch(sp, limit, 5.0)
    f, tf = Path(f"{VOL}/eval/{name}.jsonl"), Path(f"{VOL}/data/{_key(sha)}/tools.json")
    for q, h in ((f, psha), (tf, sha["tools"])):
        assert hashlib.sha256(q.read_bytes()).hexdigest() == h, f"{q.name} khác bản đã gửi"
    repo, rev = MODELS[size]
    mdir = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"])
    tok, items, tools = AutoTokenizer.from_pretrained(mdir), core.load_rows(f), json.loads(tf.read_text(encoding="utf-8"))
    m = core.load_base(mdir, True)
    for tag in ("base", "lora"):
        out = Path(f"{VOL}/eval/{name}.{tag}.jsonl")
        if tag == "lora":
            m = PeftModel.from_pretrained(m, f"{VOL}/runs/{run}/final/adapter")
        if out.is_file():  # container bị thu hồi rồi chạy lại: không sinh lại phần đã xong
            continue

        def log(t: str) -> None:
            print(f"[{tag}]{t}, đã tiêu ~${sp():.3f}/{limit:.3f}", flush=True)

        o = core.generate_prompts(m, tok, [{k: v for k, v in it.items() if k != "model"} for it in items if it.get("model", tag) == tag], tools, log=log)
        out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in o), encoding="utf-8")
        sp.last = 0
        sp()
        vol.commit()
    print("XONG", round(sp(), 3), flush=True)
    return {"status": "done", "spent_total_usd": round(sp(), 3)}


@app.function(image=image, volumes={"/vol": vol}, cpu=4.0, memory=24576, timeout=20 * 60)
def merge_fn(size: str, run: str) -> dict:
    """W' = W + ΔW (CPU, ~$0,03). Đầu vào cho GGUF Q4_K_M ở Giai đoạn 4."""
    import sys

    sys.path.insert(0, "/root")
    import chat_qlora_core as core
    from huggingface_hub import snapshot_download

    vol.reload()
    sp = Spend(Path(f"{VOL}/spend.json"), f"merge-{run}")  # tính theo giá GPU: ghi dư, không ghi thiếu
    repo, rev = MODELS[size]
    r = core.merge(snapshot_download(repo, revision=rev), f"{VOL}/runs/{run}/final/adapter", f"{VOL}/runs/{run}/merged")
    sp()
    vol.commit()
    return r


# ───────────────────────── máy cục bộ ─────────────────────────
def _sha() -> dict:
    s = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    for k, h in s.items():
        f = DATA / ("tools.json" if k == "tools" else f"{k}.jsonl")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == h, f"{f.name} khác manifest: chạy lại scripts/build_chat_dataset.py"
    return s


def _run_name(size: str, sha: dict, smoke: bool) -> str:
    return f"{'smoke-' if smoke else ''}qwen25-{size}-{_key(sha)[:8]}"


def _profile() -> None:
    assert os.environ.get("MODAL_PROFILE") == PROFILE, f"Phải chạy với MODAL_PROFILE={PROFILE} (tài khoản huấn luyện)"


def _estimate(size: str, epochs: int) -> tuple[float, float]:
    # 1.219 token/mẫu (đo bằng tokenizer thật); val: 1 lượt tính loss mỗi epoch ≈ 1/3 giá huấn luyện; +3 phút tải/khởi động/lưu; +12 phút sinh val (chưa đo)
    tok = 2500 * 1219 * epochs + 250 * 1219 * epochs / 3
    return tuple((tok / v + 15 * 60) * RATE_S for v in reversed(TOK_S[size]))


def _print_estimate(size: str, epochs: int, smoke: bool) -> None:
    lo, hi = _estimate(size, epochs)
    print(f"{MODELS[size][0]} | {GPU} ${RATE_S * 3600:.2f}/giờ (GPU+CPU+RAM)")
    if smoke:
        print(f"  chạy thử 12 bước: trần cứng ${SMOKE_CAP_USD}")
    else:
        print(f"  {epochs} epoch + sinh val: ước tính ${lo:.2f}–${hi:.2f} ({lo / RATE_S / 60:.0f}–{hi / RATE_S / 60:.0f} phút), trần cứng ${TRAIN_CAP_USD} (mọi lần cộng lại ≤ ${CAP_USD})")


@app.local_entrypoint()
def main(size: str = "1.5b", epochs: int = 2, smoke: bool = False, go: bool = False, gen: bool = True, prompts: str = "") -> None:
    """Entrypoint DUY NHẤT của file, để `modal run file.py` không cần ::tên. --prompts file.jsonl: sinh câu của W và W + ΔW để chấm (Giai đoạn 3, scripts/chat_phase3.py)."""
    sha = _sha()
    if prompts:
        f = Path(prompts)
        raw = f.read_bytes()
        print(f"Sinh {len(raw.splitlines())} prompt trong {f.name}; trần cứng Giai đoạn 3: ${PHASE3_CAP_USD}")
        if go:
            _profile()
            with vol.batch_upload() as b:  # không force: trùng tên thì báo lỗi, không đè kết quả cũ
                b.put_file(str(f), f"/eval/{f.name}")
            eval_fn.spawn(size, _run_name(size, sha, False), f.stem, hashlib.sha256(raw).hexdigest(), sha)
            print(f"Đã gửi. Log: python -m modal app logs {app.app_id} --tail 200")
        return
    run = _run_name(size, sha, smoke)
    over = {"epochs": epochs} | ({"max_steps": 12, "log_every": 1, "save_every": 6, "eval_n": 32, "epochs": 1} if smoke else {})
    _print_estimate(size, epochs, smoke)
    if not go:
        print("Chưa gửi gì. Thêm --go để chạy (nhớ `modal run --detach`).")
        return
    _profile()
    dst = f"/data/{_key(sha)}"
    try:
        have = {Path(e.path).name for e in vol.listdir(dst)}
    except Exception:  # noqa: BLE001 — thư mục chưa có
        have = set()
    if not {"train.jsonl", "val.jsonl", "test.jsonl", "tools.json"} <= have:
        with vol.batch_upload(force=True) as b:
            for f in ("train.jsonl", "val.jsonl", "test.jsonl", "tools.json", "manifest.json"):
                b.put_file(str(DATA / f), f"{dst}/{f}")
        print("Đã tải dữ liệu lên volume vnfire-chat.")
    c = train_fn.spawn(size, run, over, smoke, gen and not smoke, sha)  # lời gọi CUỐI CÙNG: detach giữ sống cái này
    print(f"\nĐã gửi {c.object_id}. TẮT MÁY ĐƯỢC NGAY nếu lệnh này chạy với --detach.\nXem log:  python -m modal app logs {app.app_id} --tail 200\n"
          f"Dừng:     python -m modal app stop {app.app_id}")


def status(size: str, smoke: bool) -> None:
    _profile()
    for p in (f"runs/{_run_name(size, _sha(), smoke)}/status.json", "spend.json"):
        try:
            print(p, b"".join(vol.read_file(p)).decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            print(p, "chưa có:", type(e).__name__)


def fetch(size: str) -> None:
    _profile()
    try:
        for e in vol.listdir("eval"):
            f = ROOT / "reports" / "chat" / "phase3" / Path(e.path).name
            if e.type.name == "FILE" and not f.is_file():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"".join(vol.read_file(e.path)))
                print("đã tải", f.relative_to(ROOT))
    except Exception as e:  # noqa: BLE001 — chưa có Giai đoạn 3
        print("eval chưa có:", type(e).__name__)
    run = _run_name(size, _sha(), False)
    for sub, dst in (("final", ROOT / "models" / "chat" / run), ("", ROOT / "reports" / "chat" / "runs" / run)):
        base = f"runs/{run}/{sub}".rstrip("/")
        for e in vol.listdir(base, recursive=bool(sub)):
            if e.type.name != "FILE" or (not sub and not e.path.endswith((".json", ".jsonl"))):
                continue
            f = dst / e.path.removeprefix(base).lstrip("/")
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("wb") as h:
                for ch in vol.read_file(e.path):
                    h.write(ch)
            print("đã tải", f.relative_to(ROOT))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["estimate", "status", "fetch"])
    ap.add_argument("--size", default="1.5b", choices=list(MODELS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "estimate":
        _sha()
        for z in MODELS:
            for ep in (2, 3):
                _print_estimate(z, ep, False)
    elif a.cmd == "status":
        status(a.size, a.smoke)
    else:
        fetch(a.size)
