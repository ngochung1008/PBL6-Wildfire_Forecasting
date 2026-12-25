"""Lõi QLoRA của trợ lý VNFire: mã hoá hội thoại, vòng huấn luyện resume được, sinh câu trả lời, gộp W' = W + ΔW.

Không phụ thuộc Modal nên thử được ở máy (tests/unit/test_chat_qlora_core.py chạy bằng mô hình Qwen2 tí hon trên CPU).
Vòng lặp tự viết (không dùng Trainer) để: dừng đúng ngân sách, tiếp tục đúng micro-batch, chỉ tính logits ở token có nhãn.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # attention + MLP


@dataclass
class Cfg:
    model_dir: str
    data_dir: str
    out_dir: str
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 2e-4
    warmup: float = 0.05
    weight_decay: float = 0.01
    epochs: int = 2
    micro_bs: int = 4
    accum: int = 4
    max_len: int = 2304
    clip: float = 1.0
    save_every: int = 20  # bước tối ưu
    log_every: int = 5
    eval_n: int = 250
    seed: int = 2026
    four_bit: bool = True
    max_steps: int = 0  # > 0: chạy thử


def load_rows(p: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def encode(tok, msgs: list[dict], tools: list[dict]) -> tuple[list[int], list[int]]:
    """input_ids và labels: chỉ học phần trợ lý sinh ra (lời gọi công cụ, câu trả lời, <|im_end|>), không học JSON công cụ."""
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    head, tail = "<|im_start|>assistant\n", "<|im_end|>"
    spans, i = [], 0
    while (a := text.find(head, i)) >= 0:
        b = text.index(tail, a) + len(tail)
        spans.append((a + len(head), b))
        i = b
    if len(spans) != sum(m["role"] == "assistant" for m in msgs):
        raise ValueError("số lượt trợ lý trong template không khớp")
    lab, s = [-100] * len(ids), 0
    for k, (x, y) in enumerate(off):
        while s < len(spans) and x >= spans[s][1]:
            s += 1
        if s < len(spans) and x >= spans[s][0] and y <= spans[s][1]:
            lab[k] = ids[k]
    return ids, lab


def plan(lengths: list[int], epoch: int, micro_bs: int, accum: int, seed: int) -> list[list[int]]:
    """Thứ tự micro-batch của một epoch — xác định hoàn toàn bởi (seed, epoch) nên resume đúng chỗ. Gom câu dài gần nhau."""
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    big = micro_bs * accum * 4
    mb = []
    for i in range(0, len(idx), big):
        chunk = sorted(idx[i:i + big], key=lambda j: lengths[j])
        mb += [chunk[j:j + micro_bs] for j in range(0, len(chunk), micro_bs)]
    rng.shuffle(mb)
    return mb[: len(mb) // accum * accum]


def _collate(items: list[tuple[list[int], list[int]]], pad: int, device):
    import torch

    n = max(len(a) for a, _ in items)
    ids = torch.full((len(items), n), pad)
    lab = torch.full((len(items), n), -100)
    att = torch.zeros((len(items), n), dtype=torch.long)
    for i, (a, b) in enumerate(items):
        ids[i, : len(a)], lab[i, : len(b)], att[i, : len(a)] = torch.tensor(a), torch.tensor(b), 1
    return ids.to(device), lab.to(device), att.to(device)


def loss_sum(model, ids, lab, att):
    """(tổng cross-entropy, số token có nhãn). Chỉ chiếu lm_head ở vị trí có nhãn → tiết kiệm bộ nhớ vocab 151k."""
    import torch.nn.functional as F

    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = lm.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    m = y != -100
    logits = lm.lm_head(h[m].to(lm.lm_head.weight.dtype)).float()
    return F.cross_entropy(logits, y[m], reduction="sum"), int(m.sum())


def load_base(model_dir: str, four_bit: bool, train: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    cuda = torch.cuda.is_available()
    kw: dict[str, Any] = {"dtype": torch.bfloat16 if cuda else torch.float32, "attn_implementation": "sdpa"}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16 if cuda else torch.float32)
        kw["device_map"] = {"": 0 if cuda else "cpu"}
    m = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    return m if four_bit or not cuda else m.to("cuda")


def _last_ckpt(out: Path) -> Path | None:
    c = sorted((p for p in out.glob("ckpt-*") if (p / "state.json").is_file()), key=lambda p: int(p.name.split("-")[1]))
    return c[-1] if c else None


def train(cfg: Cfg, commit: Callable[[], None] = lambda: None, spent: Callable[[], float] = lambda: 0.0, cap_usd: float = math.inf,
          log: Callable[..., None] = print) -> dict:
    """Trả trạng thái: done | stopped_budget. spent() = USD đã dùng tính tới hiện tại (kể cả các lần chạy trước)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    out, data = Path(cfg.out_dir), Path(cfg.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final" / "result.json").is_file():
        log("Đã huấn luyện xong từ trước, không chạy lại.")
        return json.loads((out / "final" / "result.json").read_text(encoding="utf-8"))
    torch.manual_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_dir)
    tools = json.loads((data / "tools.json").read_text(encoding="utf-8"))
    enc = {k: [encode(tok, x["messages"], tools) for x in load_rows(data / f"{k}.jsonl")] for k in ("train", "val")}
    enc["val"] = enc["val"][: cfg.eval_n]
    longest = max(len(a) for v in enc.values() for a, _ in v)
    if longest > cfg.max_len:
        raise ValueError(f"có mẫu dài {longest} token > max_len {cfg.max_len}: không cắt cụt, hãy tăng max_len")
    lens = [len(a) for a, _ in enc["train"]]

    base = load_base(cfg.model_dir, cfg.four_bit)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}) \
        if cfg.four_bit else base
    ck = _last_ckpt(out)
    if ck:
        model = PeftModel.from_pretrained(base, str(ck / "adapter"), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=TARGETS,
                                                bias="none", task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    dev = params[0].device
    cuda = dev.type == "cuda"
    per_epoch = len(plan(lens, 0, cfg.micro_bs, cfg.accum, cfg.seed)) // cfg.accum
    total = cfg.max_steps or per_epoch * cfg.epochs
    warm = max(1, int(total * cfg.warmup))

    def lr_at(s: int) -> float:  # warmup tuyến tính rồi cosine về 0
        return cfg.lr * ((s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    step, hist, best = 0, [], {"val_loss": math.inf, "step": 0}
    if ck:
        st = json.loads((ck / "state.json").read_text(encoding="utf-8"))
        opt.load_state_dict(torch.load(ck / "optimizer.pt", map_location=dev, weights_only=True))
        step, hist, best = st["step"], st["history"], st["best"]
        log(f"Tiếp tục từ {ck.name}: bước {step}/{total}")
    log(f"Tham số huấn luyện {sum(p.numel() for p in params):,}; {len(lens)} mẫu, {sum(lens):,} token/epoch, dài nhất {longest}; {per_epoch} bước/epoch × {cfg.epochs}")

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda)

    def save(d: Path, extra: dict) -> None:
        tmp = d.with_name(d.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(str(tmp / "adapter"))
        if d.name.startswith("ckpt-"):
            torch.save(opt.state_dict(), tmp / "optimizer.pt")
        name = "state.json" if d.name.startswith("ckpt-") else "result.json"
        (tmp / name).write_text(json.dumps(extra, ensure_ascii=False, indent=1), encoding="utf-8")
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)
        commit()

    def checkpoint() -> None:
        save(out / f"ckpt-{step}", {"step": step, "history": hist, "best": best, "cfg": asdict(cfg)})
        for p in sorted(out.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]) if p.name[5:].isdigit() else -1)[:-2]:
            shutil.rmtree(p, ignore_errors=True)

    def status(s: str, **kw) -> dict:
        d = {"status": s, "step": step, "total_steps": total, "spent_usd": round(spent(), 3), "best": best, "last": hist[-1] if hist else None, **kw}
        (out / "status.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        return d

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        o = sorted(range(len(enc["val"])), key=lambda i: len(enc["val"][i][0]))
        s = n = 0
        for i in range(0, len(o), cfg.micro_bs * 2):
            with amp():
                a, b = loss_sum(model, *_collate([enc["val"][j] for j in o[i:i + cfg.micro_bs * 2]], tok.pad_token_id, dev))
            s, n = s + float(a), n + b
        model.train()
        return s / n

    model.train()
    if cuda:  # thử ngay lô dài nhất: thiếu bộ nhớ thì vỡ ở phút đầu, không phải giữa chừng
        with amp():
            a, b = loss_sum(model, *_collate(sorted(enc["train"], key=lambda e: len(e[0]))[-cfg.micro_bs:], tok.pad_token_id, dev))
        (a / b).backward()
        opt.zero_grad(set_to_none=True)
        log(f"Lô dài nhất ({cfg.micro_bs} × {max(lens)} token): đỉnh {torch.cuda.max_memory_allocated() / 1e9:.1f} GB / {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.cuda.empty_cache()
    t0, s0, warned = time.time(), step, False
    while step < total:
        ep = step // per_epoch
        mbs = plan(lens, ep, cfg.micro_bs, cfg.accum, cfg.seed)
        k = (step % per_epoch) * cfg.accum
        group = [[enc["train"][j] for j in b] for b in mbs[k:k + cfg.accum]]
        torch.manual_seed(cfg.seed + step)  # dropout lặp lại được sau resume
        n = sum(sum(y != -100 for y in lab[1:]) for g in group for _, lab in g)
        tl = 0.0
        for g in group:
            with amp():
                a, _ = loss_sum(model, *_collate(g, tok.pad_token_id, dev))
            (a / n).backward()
            tl += float(a.detach())
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        sec = (time.time() - t0) / (step - s0)
        if not math.isfinite(tl):
            raise FloatingPointError(f"loss không hữu hạn ở bước {step}")
        if step % cfg.log_every == 0 or step == total:
            hist.append({"step": step, "loss": round(tl / n, 4), "lr": round(lr_at(step - 1), 7), "grad_norm": round(float(gn), 3)})
            log(f"bước {step}/{total} loss {tl / n:.4f} lr {lr_at(step - 1):.2e} |g| {float(gn):.2f} {sec:.1f}s/bước còn ~{sec * (total - step) / 60:.0f} phút, đã tiêu ~${spent():.2f}")
            status("running", sec_per_step=round(sec, 2), eta_min=round(sec * (total - step) / 60, 1))
        if step % per_epoch == 0 or step == total:
            v = evaluate()
            log(f"== hết epoch {step / per_epoch:.1f}: val loss {v:.4f}")
            hist.append({"step": step, "val_loss": round(v, 5)})
            if v < best["val_loss"]:
                best = {"val_loss": round(v, 5), "step": step}
                save(out / "best", {"step": step, "val_loss": v, "cfg": asdict(cfg)})
        if step % cfg.save_every == 0 or step == total:
            checkpoint()
        if spent() >= cap_usd and step < total:
            checkpoint()
            log(f"DỪNG vì chạm trần ${cap_usd:.2f}. Đã lưu bước {step}; chạy lại cùng lệnh với trần cao hơn để tiếp tục.")
            r = status("stopped_budget")
            commit()
            return r
        if not warned and step - s0 == 10:
            warned = True
            need = spent() + (total - step) / 10 * (time.time() - t0) * (spent.rate if hasattr(spent, "rate") else 0)
            log(f"Ước tính sau 10 bước: tổng ~${need:.2f} (trần ${cap_usd:.2f})")
            if need > cap_usd:
                checkpoint()
                r = status("stopped_budget", projected_usd=round(need, 2))
                log("DỪNG SỚM: tốc độ thật cho thấy không thể xong trong trần chi phí.")
                commit()
                return r
    if (out / "best" / "adapter").is_dir():
        shutil.copytree(out / "best" / "adapter", out / "final.tmp" / "adapter", dirs_exist_ok=True)
    r = status("done", peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if cuda else None)
    r |= {"cfg": asdict(cfg), "history": hist}
    tok.save_pretrained(str(out / "final.tmp" / "adapter"))
    (out / "final.tmp" / "result.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.rmtree(out / "final", ignore_errors=True)
    os.replace(out / "final.tmp", out / "final")
    commit()
    return r


# ───────────────────────── sinh câu trả lời để chấm (Giai đoạn 3) ─────────────────────────
def eval_items(rows: list[dict]) -> list[dict]:
    """Mỗi lượt trợ lý là một câu chấm; ngữ cảnh trước đó là đáp án vàng + JSON công cụ thật (teacher forcing)."""
    out = []
    for x in rows:
        t = -1
        for i, m in enumerate(x["messages"]):
            t += m["role"] == "user"
            if m["role"] == "assistant":
                out.append({"id": f"{x['id']}#{i}", "row": x["id"], "msg": i, "turn": t, "type": "call" if m.get("tool_calls") else "text"})
    return out


def as_prompts(rows: list[dict]) -> list[dict]:
    """eval_items kèm sẵn `messages` đứng trước lượt cần sinh."""
    by = {x["id"]: x for x in rows}
    return [it | {"messages": by[it["row"]]["messages"][: it["msg"]]} for it in eval_items(rows)]


def generate_prompts(model, tok, items: list[dict], tools: list[dict], bs: int = 16, max_new: int = 640, log: Callable[..., None] = print) -> list[dict]:
    """Sinh greedy cho từng {id, messages}; trả lại mục đó (bỏ messages) kèm output, n_new."""
    import torch

    txt = {it["id"]: tok.apply_chat_template(it["messages"], tools=tools, tokenize=False, add_generation_prompt=True) for it in items}
    assert len(txt) == len(items), "id trùng nhau"
    items = sorted(({k: v for k, v in it.items() if k != "messages"} for it in items), key=lambda it: len(txt[it["id"]]))
    tok.padding_side = "left"
    model.eval()
    model.config.use_cache = True
    t0 = time.time()
    for i in range(0, len(items), bs):
        b = items[i:i + bs]
        e = tok([txt[it["id"]] for it in b], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            o = model.generate(**e, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                               pad_token_id=tok.pad_token_id)
        for it, z in zip(b, o[:, e["input_ids"].shape[1]:]):
            it["output"] = tok.decode(z, skip_special_tokens=True).strip()
            it["n_new"] = int((z != tok.pad_token_id).sum())
        log(f"  sinh {min(i + bs, len(items))}/{len(items)} ({time.time() - t0:.0f}s)")
    return items


def generate(model, tok, rows: list[dict], tools: list[dict], bs: int = 16, max_new: int = 640, log: Callable[..., None] = print) -> list[dict]:
    return generate_prompts(model, tok, as_prompts(rows), tools, bs, max_new, log)


def merge(model_dir: str, adapter_dir: str, out_dir: str) -> dict:
    """W' = W + ΔW ở float32 trên CPU, lưu bfloat16 safetensors (đầu vào để lượng tử hoá GGUF Q4_K_M). Kiểm tra logits trước/sau gộp."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32), adapter_dir).eval()
    ids = torch.arange(100, 132)[None] % m.config.vocab_size
    with torch.inference_mode():
        a = m(input_ids=ids).logits
        w = m.merge_and_unload()
        b = w(input_ids=ids).logits
    err = float((a - b).abs().max())
    if err > 1e-2 * float(a.abs().max()):
        raise RuntimeError(f"gộp sai: lệch logits {err}")
    w.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(out_dir)
    return {"max_logit_diff": err, "out": out_dir}
