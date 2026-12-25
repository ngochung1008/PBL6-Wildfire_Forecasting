"""Thử lõi QLoRA bằng mô hình Qwen2 tí hon (ngẫu nhiên) trên CPU: nhãn, resume, trần chi phí, sinh, gộp W' = W + ΔW.

Cần peft và thư mục tokenizer Qwen2.5 (biến CHAT_TOK_DIR); thiếu thì bỏ qua.
    CHAT_TOK_DIR=... python -m pytest tests/unit/test_chat_qlora_core.py -q
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("peft")
TOK, DATA = os.environ.get("CHAT_TOK_DIR", ""), Path(__file__).resolve().parents[2] / "data" / "chat" / "v1"
pytestmark = pytest.mark.skipif(not TOK or not (DATA / "train.jsonl").is_file(), reason="thiếu CHAT_TOK_DIR hoặc data/chat/v1")

from modal_apps import chat_qlora_core as core  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    d = tmp_path_factory.mktemp("chat")
    tok = AutoTokenizer.from_pretrained(TOK)
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, tie_word_embeddings=True, max_position_embeddings=4096)).save_pretrained(d / "m")
    tok.save_pretrained(d / "m")
    (d / "data").mkdir()
    for k, n in (("train", 36), ("val", 6)):
        rows = sorted(core.load_rows(DATA / f"{k}.jsonl"), key=lambda x: sum(len(m["content"]) for m in x["messages"]))[:n]
        (d / "data" / f"{k}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    (d / "data" / "tools.json").write_bytes((DATA / "tools.json").read_bytes())
    return d, tok


def cfg(d, out, **k):
    return core.Cfg(**({"model_dir": str(d / "m"), "data_dir": str(d / "data"), "out_dir": str(d / out), "micro_bs": 2, "accum": 2, "epochs": 1,
                        "save_every": 2, "log_every": 1, "lr": 5e-3, "four_bit": False} | k))


def test_labels_cover_exactly_assistant_turns(env):
    _, tok = env
    tools = json.loads((DATA / "tools.json").read_text(encoding="utf-8"))
    for x in core.load_rows(DATA / "test.jsonl")[:60]:
        ids, lab = core.encode(tok, x["messages"], tools)
        got = tok.decode([i for i, y in zip(ids, lab) if y != -100])
        parts = got.split("<|im_end|>")
        asst = [m for m in x["messages"] if m["role"] == "assistant"]
        assert len(parts) == len(asst) + 1 and parts[-1] == ""
        for p, m in zip(parts, asst):
            if m.get("tool_calls"):
                assert p.count("<tool_call>") == len(m["tool_calls"]) and "tool_response" not in p
            else:
                assert p == m["content"]


def test_system_user_and_tool_json_are_masked(env):
    _, tok = env
    tools = json.loads((DATA / "tools.json").read_text(encoding="utf-8"))
    for x in core.load_rows(DATA / "val.jsonl")[:60]:
        ids, lab = core.encode(tok, x["messages"], tools)
        hidden = tok.decode([i for i, y in zip(ids, lab) if y == -100])
        for m in x["messages"]:
            if m["role"] in ("system", "user", "tool"):
                assert m["content"].strip() in hidden
        assert hidden.count("<|im_start|>assistant") == sum(m["role"] == "assistant" for m in x["messages"])
        assert '"parameters"' in hidden and all(y in (-100, i) for i, y in zip(ids, lab))


def test_loss_matches_transformers(env):
    import torch

    d, tok = env
    m = core.load_base(str(d / "m"), False)
    tools = json.loads((DATA / "tools.json").read_text(encoding="utf-8"))
    it = [core.encode(tok, x["messages"], tools) for x in core.load_rows(d / "data" / "val.jsonl")[:3]]
    ids, lab, att = core._collate(it, tok.pad_token_id, "cpu")
    with torch.no_grad():
        a, n = core.loss_sum(m, ids, lab, att)
        b = m(input_ids=ids, attention_mask=att, labels=lab).loss
    assert abs(float(a) / n - float(b)) < 1e-3


def test_resume_equals_uninterrupted_and_budget_stop(env):
    from safetensors.torch import load_file

    d, _ = env
    a = core.train(cfg(d, "full"), log=lambda *_: None)
    assert a["status"] == "done"
    losses = [h["loss"] for h in a["history"] if "loss" in h]
    assert losses[-1] < losses[0]
    n = {"k": 0}

    def spent():  # chạm trần giữa chừng
        n["k"] += 1
        return 0.0 if n["k"] < 9 else 1.0

    b = core.train(cfg(d, "cut"), spent=spent, cap_usd=0.5, log=lambda *_: None)
    assert b["status"] == "stopped_budget" and 0 < b["step"] < a["total_steps"]
    c = core.train(cfg(d, "cut"), log=lambda *_: None)  # chạy lại cùng lệnh → tiếp tục
    assert c["status"] == "done"
    x, y = (load_file(str(d / o / f"ckpt-{a['total_steps']}" / "adapter" / "adapter_model.safetensors")) for o in ("full", "cut"))
    assert x.keys() == y.keys() and max(float((x[k] - y[k]).abs().max()) for k in x) < 1e-5
    assert len(list((d / "cut").glob("ckpt-*"))) == 2  # chỉ giữ 2 checkpoint
    assert {k.split(".")[-3] for k in x} == set(core.TARGETS)


def test_merge_and_generate(env):
    d, tok = env
    r = core.merge(str(d / "m"), str(d / "full" / "final" / "adapter"), str(d / "merged"))
    assert r["max_logit_diff"] < 1e-2 and (d / "merged" / "model.safetensors").is_file()
    rows = core.load_rows(d / "data" / "val.jsonl")[:3]
    tools = json.loads((DATA / "tools.json").read_text(encoding="utf-8"))
    o = core.generate(core.load_base(str(d / "merged"), False), tok, rows, tools, bs=2, max_new=4, log=lambda *_: None)
    assert len(o) == len(core.eval_items(rows)) and all("output" in x for x in o)


def test_four_bit_path(env):
    pytest.importorskip("bitsandbytes")
    d, _ = env
    r = core.train(cfg(d, "nf4", four_bit=True, max_steps=2), log=lambda *_: None)
    assert r["status"] == "done"
