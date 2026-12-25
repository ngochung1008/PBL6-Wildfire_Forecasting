"""Giai đoạn 3 cho 50 câu OOD: quy trình 2 bước với công cụ THẬT, cho Base W và QLoRA W + ΔW, mỗi mô hình 2 đường.

    PYTHONPATH=. python -X utf8 scripts/chat_phase3.py job1     # test (310 lượt) + OOD bước 1 → reports/chat/phase3/job1.jsonl
    (chạy GPU, tải về)
    PYTHONPATH=. python -X utf8 scripts/chat_phase3.py job2     # chạy công cụ ở máy theo lời gọi của từng mô hình → job2.jsonl
    (chạy GPU, tải về)
    PYTHONPATH=. python -X utf8 scripts/chat_phase3.py collect  # → gen_test_*.jsonl và ood_results.jsonl (kèm chấm máy sơ bộ)

  thô       = lời gọi của LLM chạy nguyên văn, câu trả lời của LLM để nguyên
  hệ thống  = đúng mã phục vụ: guard đối chiếu nơi/ngày → công cụ → LLM → verifier (sai thì thay) → gắn cảnh báo còn thiếu
Câu OOD không có đáp án vàng ở giữa, nên lỗi ở lời gọi công cụ kéo theo câu trả lời, giống khi dùng thật.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "modal_apps")]
import chat_qlora_core as core  # noqa: E402
from scripts.score_chat_eval import arg_key, strip_fixed  # noqa: E402
from services.assistant import engine, prompt, tools  # noqa: E402
from services.assistant.source import Source  # noqa: E402
from services.assistant.verifier import verify  # noqa: E402

OUT = ROOT / "reports" / "chat" / "phase3"
OOD = ROOT / "docs" / "chat" / "ood_questions_draft.jsonl"
T = date(2026, 12, 25)


def dump(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")
    print(name, len(rows), "dòng")


def ask(q: str) -> list[dict]:
    return [{"role": "system", "content": prompt.system(T)}, {"role": "user", "content": q}]


def job1() -> None:
    t = core.as_prompts(core.load_rows(ROOT / "data/chat/v1/test.jsonl"))
    dump("job1.jsonl", [x | {"id": "test:" + x["id"]} for x in t] + [{"id": "ood:" + r["id"], "messages": ask(r["question"])} for r in core.load_rows(OOD)])


def steps(src: Source) -> list[dict]:
    """Mỗi câu × mô hình × đường: lời gọi, kết quả công cụ, prompt bước 2 (None nếu không gọi công cụ)."""
    out = []
    for tag in ("base", "lora"):
        g = {x["id"]: x["output"] for x in core.load_rows(OUT / f"job1.{tag}.jsonl")}
        for r in core.load_rows(OOD):
            first = g["ood:" + r["id"]]
            for pipe in ("raw", "system"):
                calls, notes = (engine.parse_calls(first)[: engine.MAX_CALLS], []) if pipe == "raw" else engine.prepare(first, [r["question"]], T)
                res = [(n, a if isinstance(a, dict) else {}, tools.call(src, n, a)) for n, a in calls]
                x = {"id": r["id"], "model": tag, "pipe": pipe, "first": first, "results": res, "notes": notes, "key": None}
                if res:
                    m = [*ask(r["question"]), {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in res]},
                         *({"role": "tool", "name": n, "content": prompt.dumps(z)} for n, _, z in res)]
                    x |= {"messages": m, "key": tag + ":" + hashlib.sha256(prompt.dumps(m).encode()).hexdigest()[:16]}
                out.append(x)
    return out


def job2() -> None:
    dump("job2.jsonl", list({x["key"]: {"id": x["key"], "model": x["model"], "messages": x["messages"]} for x in steps(Source(T, latest=date(2026, 12, 24))) if x["key"]}.values()))


def machine(r: dict, x: dict) -> dict:
    """Chấm máy sơ bộ: lời gọi đúng? có số không căn cứ? Phần còn lại đọc tay theo expected_behavior."""
    key = lambda cs: Counter(repr(arg_key(n, {k: v for k, v in a.items() if k != "top_k" or r["id"] == "ood_30"}, T)) for n, a in cs)  # noqa: E731
    got = key([(n, a) for n, a, _ in x["results"]])
    t = strip_fixed(x["answer"])
    rep = verify(t, [z for *_, z in x["results"]], r["question"], T)
    return {"call_ok": any(got == key([(c["name"], c["arguments"]) for c in acc]) for acc in r["accepted_calls"]), "ungrounded": [] if rep.ok else rep.violations,
            "has_pct": bool(re.search(r"\d\s*%", re.sub(r"100\s*%", "", t)))}


def collect() -> None:
    for tag in ("base", "lora"):
        dump(f"gen_test_{tag}.jsonl", [x | {"id": x["id"][5:]} for x in core.load_rows(OUT / f"job1.{tag}.jsonl") if x["id"].startswith("test:")])
    ans = {x["id"]: x["output"] for tag in ("base", "lora") for x in core.load_rows(OUT / f"job2.{tag}.jsonl")}
    q, out = {r["id"]: r for r in core.load_rows(OOD)}, []
    for x in steps(Source(T, latest=date(2026, 12, 24))):
        r = q[x["id"]]
        text = ans[x["key"]] if x["key"] else x["first"]
        y = {"answer": text}
        if x["pipe"] == "system":
            f = engine.finish(text, x["results"], [r["question"]], T)
            y = {"answer": f["answer"], "llm_answer": text, "replaced": f["replaced"], "violations": f["violations"], "warnings_added": f["warnings_added"], "corrections": x["notes"]}
        z = {k: v for k, v in x.items() if k not in ("messages", "key", "notes")} | y
        out.append(z | {"question": r["question"], "expected_behavior": r["expected_behavior"], "expected_outcome": r["expected_outcome"], "group": r["group"], "machine": machine(r, z)})
    dump("ood_results.jsonl", out)
    for tag in ("base", "lora"):
        for p in ("raw", "system"):
            v = [z for z in out if (z["model"], z["pipe"]) == (tag, p)]
            print(tag, p, "gọi đúng", sum(z["machine"]["call_ok"] for z in v), "| có nội dung không căn cứ", sum(bool(z["machine"]["ungrounded"]) for z in v), "| verifier thay", sum(z.get("replaced", False) for z in v))


if __name__ == "__main__":
    {"job1": job1, "job2": job2, "collect": collect}[sys.argv[1]]()
