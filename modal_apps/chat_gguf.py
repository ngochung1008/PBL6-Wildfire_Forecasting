"""Giai đoạn 4, bước 2: W' = W + ΔW → GGUF Q4_K_M, rồi đo trên CPU Modal (tốc độ, RAM, câu trả lời để chấm lại).

    $env:MODAL_PROFILE = "ngocthaodn0109"; $env:PYTHONUTF8 = "1"
    python -m modal run modal_apps/chat_gguf.py --job build                       # gộp + kiểm logits + lượng tử hoá (một lần; $env:CHAT_QUANT = "Q8_0" để dựng bản khác)
    python -m modal run modal_apps/chat_gguf.py --job gen --prompts job1.jsonl     # sinh câu, chia nhiều container CPU, mỗi container chạy tuần tự
    python -m modal run modal_apps/chat_gguf.py --job chain --prompts job2.jsonl   # hai bước liền nhau, đo thời gian trọn một câu hỏi
    python -m modal run modal_apps/chat_gguf.py --job cold --n 3                   # khởi động lạnh, đo từ phía người gọi

Chi phí chặn bằng timeout × số container tối đa của từng hàm (in ra trước khi chạy). CPU đặt giới hạn CỨNG (cpu=(n, n)): nếu không,
Modal cho container mượn thêm lõi rảnh, số đo đẹp hơn thực tế và tính tiền theo lõi đã dùng.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "chat" / "phase4"
PROFILE = "ngocthaodn0109"
RUN = "qwen25-1.5b-effbb0f6"
BASE, BASE_REV = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
QUANT = os.environ.get("CHAT_QUANT", "Q4_K_M")  # hoặc Q8_0; chỉ đọc ở máy cục bộ rồi truyền vào hàm
gguf = "/vol/gguf/{}-{}.gguf".format
TAG = "b13710"
BIN_SHA = "6ba5cdcfdaba4168a839c376a87619314eaa0fa2722d8e2653572556d8387c1c"
CPU, MEM = float(os.environ.get("CHAT_CPU", "4")), int(os.environ.get("CHAT_MEM", "4096"))
R_CPU, R_MEM = 0.0000131, 0.00000222  # USD/giây cho 1 lõi vật lý, 1 GiB (modal.com/pricing, 25/12/2026)
SHARDS = int(os.environ.get("CHAT_SHARDS", "8"))

app = modal.App("vnfire-chat-gguf")
vol = modal.Volume.from_name("vnfire-chat")
_get = [f"curl -sSfL -o /tmp/l.tgz https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/llama-{TAG}-bin-ubuntu-x64.tar.gz",
        f"echo '{BIN_SHA}  /tmp/l.tgz' | sha256sum -c -", f"mkdir -p /opt && tar xzf /tmp/l.tgz -C /opt && mv /opt/llama-{TAG} /opt/llama && rm /tmp/l.tgz",
        "/opt/llama/llama-server --version"]
serve_image = modal.Image.debian_slim(python_version="3.11").apt_install("curl", "libgomp1").run_commands(*_get)
build_image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("curl", "libgomp1", "git").run_commands(*_get)
    .run_commands(f"git clone -q --depth 1 -b {TAG} https://github.com/ggml-org/llama.cpp /opt/src")
    .pip_install("torch==2.12.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==5.20.2", "peft==0.22.0", "accelerate==1.16.0", "huggingface_hub==2.3.0", "sentencepiece", "protobuf")
    .run_commands("pip install -q --no-deps /opt/src/gguf-py")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_file(str(ROOT / "modal_apps" / "chat_qlora_core.py"), "/root/chat_qlora_core.py")
)


@app.function(image=build_image, volumes={"/vol": vol}, cpu=(4.0, 4.0), memory=16384, timeout=20 * 60, max_containers=1)
def build_fn(texts: list[str], quant: str) -> dict:
    """Gộp ở float32, so logits trước/sau gộp trên prompt THẬT, đổi GGUF F16 → `quant`."""
    path = gguf(RUN, quant)
    import sys

    sys.path.insert(0, "/root")
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.set_num_threads(4)
    vol.reload()
    mdir = snapshot_download(BASE, revision=BASE_REV, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"])
    tok = AutoTokenizer.from_pretrained(mdir)
    m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32), f"/vol/runs/{RUN}/final/adapter").eval()
    ids = [tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"] for t in texts]
    with torch.inference_mode():
        a = [m(input_ids=i).logits[0] for i in ids]
        w = m.merge_and_unload()
        b = [w(input_ids=i).logits[0] for i in ids]
    diff = [{"n_tok": int(i.shape[1]), "max_abs": float((x - y).abs().max()), "scale": float(x.abs().max()), "top1_same": float((x.argmax(-1) == y.argmax(-1)).float().mean())} for i, x, y in zip(ids, a, b)]
    assert all(d["max_abs"] < 1e-2 * d["scale"] and d["top1_same"] > 0.999 for d in diff), diff
    md = Path("/tmp/merged")
    w.to(torch.float16).save_pretrained(md, safe_serialization=True)
    tok.save_pretrained(md)
    del m, w, a, b
    Path("/vol/gguf").mkdir(exist_ok=True)
    subprocess.run(["python", "/opt/src/convert_hf_to_gguf.py", str(md), "--outtype", "f16", "--outfile", "/tmp/f16.gguf"], check=True)
    subprocess.run(["/opt/llama/llama-quantize", "/tmp/f16.gguf", path, quant, "4"], check=True)
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    vol.commit()
    return {"logits": diff, "gguf": path, "mb": round(Path(path).stat().st_size / 2**20), "sha256": h, "sec": round(time.time() - t0)}


def _start(path: str, threads: int, extra: list[str]) -> tuple[subprocess.Popen, float]:
    import urllib.request

    t0 = time.time()
    p = subprocess.Popen(["/opt/llama/llama-server", "-m", path, "-c", "4096", "-np", "1", "-t", str(threads), "-tb", str(threads), "--host", "127.0.0.1", "--port", "8081", "--no-webui", *extra],
                         stdout=subprocess.DEVNULL, stderr=open("/tmp/llama.log", "w"))
    while True:
        try:
            if urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=1).status == 200:
                return p, time.time() - t0
        except Exception:  # noqa: BLE001 — chưa sẵn sàng
            if p.poll() is not None:
                raise RuntimeError(Path("/tmp/llama.log").read_text()[-3000:]) from None
            time.sleep(0.05)


def _complete(prompt: str, n: int = 640) -> dict:
    import urllib.request

    t0 = time.time()
    q = urllib.request.Request("http://127.0.0.1:8081/completion", json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True}).encode(), {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(q, timeout=300).read())
    t = r["timings"]
    return {"output": r["content"].strip(), "sec": round(time.time() - t0, 3), "n_prompt": r["tokens_evaluated"], "n_new_prompt": t["prompt_n"], "n_out": t["predicted_n"],
            "pp_tps": round(t.get("prompt_per_second") or 0, 1), "tg_tps": round(t.get("predicted_per_second") or 0, 1)}


def _peak_mb(p: subprocess.Popen) -> dict:
    s = Path(f"/proc/{p.pid}/status").read_text()
    o = {k: int(s.split(k + ":")[1].split()[0]) // 1024 for k in ("VmHWM", "VmRSS") if k + ":" in s}
    for f in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        if Path(f).is_file():
            o["cgroup_peak"] = int(Path(f).read_text()) // 2**20
    return o


def _cpu() -> str:
    s = Path("/proc/cpuinfo").read_text()
    return s.split("model name")[1].split("\n")[0].strip(" \t:") + (" avx512" if "avx512f" in s else "") + (" amx" if "amx_int8" in s else "")


@app.function(image=serve_image, volumes={"/vol": vol}, cpu=(CPU, CPU), memory=MEM, timeout=15 * 60, max_containers=SHARDS, scaledown_window=2)
def gen_fn(items: list[dict], warm: str, path: str, threads: int, extra: list[str]) -> dict:
    """Một container, một luồng hỏi, đúng như phục vụ một người dùng. `warm` = phần đầu prompt chung (system + 4 công cụ), nạp sẵn vào cache."""
    p, load = _start(path, threads, extra)
    try:
        w = _complete(warm, 1)
        rows = []
        for x in items:
            a = _complete(x["prompt1"]) if x.get("prompt1") else None  # đúng luồng thật: gọi công cụ, rồi diễn đạt trong cùng phiên (cache còn nguyên)
            r = {"id": x["id"]} | _complete(x["prompt"])
            rows.append(r | {"sec1": a["sec"], "sec2": r["sec"], "sec": round(a["sec"] + r["sec"], 3)} if a else r)
        return {"cpu": _cpu(), "load_s": round(load, 2), "warm_s": w["sec"], "ram_mb": _peak_mb(p), "rows": rows}
    finally:
        p.kill()


@app.function(image=serve_image, volumes={"/vol": vol}, cpu=(CPU, CPU), memory=MEM, timeout=180, max_containers=1, scaledown_window=2)
def cold_fn(prompt: str, path: str, threads: int, extra: list[str]) -> dict:
    """Token đầu tiên của câu hỏi đầu tiên sau khi thức dậy (chưa nạp cache gì)."""
    t0 = time.time()
    p, load = _start(path, threads, extra)
    a = _complete(prompt, 1)
    p.kill()
    return {"inside_s": round(time.time() - t0, 2), "load_s": round(load, 2), "first_token_s": a["sec"], "cpu": _cpu()}


# ───────────────────────── máy cục bộ ─────────────────────────
def _render():
    """messages → chuỗi prompt, đúng khuôn đã dùng ở Giai đoạn 2–3."""
    from services.assistant.chatml import render_prompt

    return render_prompt


@app.local_entrypoint()
def main(job: str, prompts: str = "", threads: int = 0, extra: str = "", n: int = 3, limit: int = 0, tag: str = "") -> None:
    import sys

    assert os.environ.get("MODAL_PROFILE") == PROFILE, f"Phải chạy với MODAL_PROFILE={PROFILE}"
    sys.path.insert(0, str(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    render = _render()
    load = lambda f: [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    base = load(ROOT / "reports/chat/phase3/job1.jsonl")
    threads, ex = threads or int(CPU), extra.split()
    rate = CPU * R_CPU + MEM / 1024 * R_MEM
    if job == "build":
        print(f"Trần: 20 phút × {4 * R_CPU + 16 * R_MEM:.6f} = ${1200 * (4 * R_CPU + 16 * R_MEM):.2f}")
        r = build_fn.remote([render(x["messages"]) for x in base[::60]], QUANT)
        (OUT / f"build{'' if QUANT == 'Q4_K_M' else '_' + QUANT}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
    elif job == "cold":
        rs = []
        for i in range(n):
            t0 = time.time()
            r = cold_fn.remote(render(base[i * 40]["messages"]), gguf(RUN, QUANT), threads, ex)
            rs.append(r | {"caller_s": round(time.time() - t0, 2)})
            print(rs[-1])
            time.sleep(12)  # để container cũ tắt hẳn
        (OUT / f"cold{tag}.json").write_text(json.dumps(rs, indent=1), encoding="utf-8")
    else:
        items = [{"id": x["id"], "prompt": render(x["messages"])} | ({"prompt1": render(x["messages"][:2])} if job == "chain" else {}) for x in load(OUT / prompts if (OUT / prompts).is_file() else ROOT / "reports/chat/phase3" / prompts) if x.get("model", "lora") == "lora"]
        items = items[:: max(1, len(items) // limit)][:limit] if limit else items
        items.sort(key=lambda x: x["prompt"][:400])  # cùng "hôm nay" đứng cạnh nhau → dùng lại cache, rẻ hơn; câu sinh ra không đổi
        k, m = min(SHARDS, len(items)), -(-len(items) // min(SHARDS, len(items)))
        print(f"{len(items)} prompt, {k} container × {CPU:g} lõi / {MEM} MiB, {threads} luồng; trần ${k * 900 * rate:.2f}")
        t0, warm = time.time(), render(base[0]["messages"][:1]).rsplit("<|im_start|>assistant", 1)[0]
        rs = list(gen_fn.map([items[i * m:(i + 1) * m] for i in range(k) if items[i * m:(i + 1) * m]], kwargs={"warm": warm, "path": gguf(RUN, QUANT), "threads": threads, "extra": ex}))
        rows = [y for r in rs for y in r.pop("rows")]
        name = Path(prompts).stem + tag
        (OUT / f"{name}.gguf.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")
        busy = sum(x["sec"] for x in rows) + sum(r["load_s"] + r["warm_s"] for r in rs)
        meta = {"containers": rs, "threads": threads, "cpu": CPU, "mem": MEM, "extra": ex, "wall_s": round(time.time() - t0), "busy_s": round(busy), "usd_est": round(busy * rate, 4)}
        (OUT / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        q = sorted(x["sec"] for x in rows)
        print(json.dumps(meta, indent=1), f"\ngiây/lượt p50 {q[len(q) // 2]:.2f} p95 {q[int(.95 * (len(q) - 1))]:.2f} max {q[-1]:.2f}")
