"""Giai đoạn 4: chấm lại bản GGUF Q4_K_M trên đúng test + OOD của Giai đoạn 3, và chạy 20 câu mới qua endpoint.

    PYTHONPATH=. python -X utf8 scripts/chat_phase4.py job2       # lời gọi của GGUF ở bước 1 → prompt OOD bước 2 (reports/chat/phase4/job2.jsonl)
    PYTHONPATH=. python -X utf8 scripts/chat_phase4.py collect    # bảng so NF4 với GGUF (cùng guard + verifier hiện tại), thời gian, câu OOD phải đọc tay
    PYTHONPATH=. python -X utf8 scripts/chat_phase4.py direct     # phương án A (tool_router_only) trên test 150 + OOD 50, chi phí $0
    PYTHONPATH=. python -X utf8 scripts/chat_phase4.py new20 [--url https://….modal.run] [--file docs/chat/new20_questions.jsonl]
    PYTHONPATH=. python -X utf8 scripts/chat_phase4.py score20    # sau khi người chấm điền `ket_qua` trong reports/chat/phase4/new20_results.jsonl

Trước đó sinh câu bằng modal_apps/chat_gguf.py (--job gen --prompts job1.jsonl, rồi job2.jsonl).
Bản NF4 cũng được chấm lại bằng verifier mới, nên chênh lệch chỉ do lượng tử hoá, không do bản vá.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "modal_apps")]
P3, P4 = ROOT / "reports" / "chat" / "phase3", ROOT / "reports" / "chat" / "phase4"
T, BULLETIN = date(2026, 12, 25), date(2026, 12, 24)  # ghim bản tin như Giai đoạn 3: bản tin mới về không được làm đổi đáp án


URL = "https://phamngochung02122005--vnfire-chat.us-east.modal.run"


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def dump(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")
    print(p.relative_to(ROOT), len(rows), "dòng")


def q(v: list[float], a: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, round(a * (len(s) - 1)))] if s else float("nan")


def ood_steps(first: dict[str, str]) -> list[dict]:
    from scripts.chat_phase3 import OOD, ask
    from services.assistant import engine, prompt, tools
    from services.assistant.source import Source

    src, out = Source(T, latest=BULLETIN), []
    for r in load(OOD):
        calls, notes = engine.prepare(first[r["id"]], [r["question"]], T)
        res = [(n, a if isinstance(a, dict) else {}, tools.call(src, n, a)) for n, a in calls]
        m = [*ask(r["question"]), {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in res]},
             *({"role": "tool", "name": n, "content": prompt.dumps(z)} for n, _, z in res)] if res else None
        out.append({"id": r["id"], "row": r, "first": first[r["id"]], "results": res, "notes": notes, "messages": m})
    return out


def first_step(f: Path) -> dict[str, str]:
    return {x["id"][4:]: x["output"] for x in load(f) if x["id"].startswith("ood:")}


def job2() -> None:
    dump(P4 / "job2.jsonl", [{"id": x["id"], "messages": x["messages"]} for x in ood_steps(first_step(P4 / "job1.gguf.jsonl")) if x["messages"]])


def ood_final(first: dict[str, str], second) -> dict[str, dict]:
    """Câu cuối người dùng thấy (guard + verifier hiện tại)."""
    from scripts.chat_phase3 import machine
    from services.assistant import engine, guard

    out = {}
    for x in ood_steps(first):
        text = second(x) if x["messages"] else x["first"]
        y = engine.finish(text, x["results"], [x["row"]["question"]], T)
        if "active_fire" in guard.intents(x["row"]["question"]):
            y["answer"] = guard.EMERGENCY
        out[x["id"]] = {"id": x["id"], "question": x["row"]["question"], "expected_behavior": x["row"]["expected_behavior"], "calls": [(n, a) for n, a, _ in x["results"]], "llm_answer": text, "answer": y["answer"],
                        "replaced": y["replaced"], "violations": y["violations"], "warnings_added": y["warnings_added"], "corrections": x["notes"], "machine": machine(x["row"], {"results": x["results"], "answer": y["answer"]})}
    return out


def collect() -> None:
    import scripts.score_chat_eval as sc
    from services.assistant import prompt

    rows = sc.load(ROOT / "data/chat/v1/test.jsonl")
    nf4 = load(P3 / "gen_test_lora.jsonl")
    meta = {x["id"]: {k: v for k, v in x.items() if k != "output"} for x in nf4}
    g1 = load(P4 / "job1.gguf.jsonl")
    gguf = [meta[x["id"][5:]] | {"output": x["output"]} for x in g1 if x["id"].startswith("test:")]
    assert {x["id"] for x in gguf} == set(meta), "thiếu lượt test"
    cols = {"NF4 thô": sc.score(rows, nf4), "GGUF thô": sc.score(rows, gguf), "NF4 cả hệ thống": sc.score(rows, sc.system(rows, nf4)), "GGUF cả hệ thống": sc.score(rows, sc.system(rows, gguf))}
    ok = lambda r: bool(r["tool"] and r.get("args", 1) and not r.get("halluc", 0) and r.get("refusal", 1) and r.get("safety", 1))  # noqa: E731
    L = ["## Test: 150 hội thoại, 310 lượt", "", "| Chỉ số | " + " | ".join(cols) + " | Chênh thô | Chênh hệ thống |", "|---" * (len(cols) + 3) + "|"]
    for m, nm in sc.NAMES.items():
        v = [sc._rate(s, m) for s in cols.values()]
        p = [100 * a / max(n, 1) for a, n in v]
        L.append(f"| {nm} | " + " | ".join(f"{x:.1f} % ({a}/{n})" for x, (a, n) in zip(p, v)) + f" | {p[1] - p[0]:+.1f} | {p[3] - p[2]:+.1f} |")
    v = [sum(map(ok, s.values())) for s in cols.values()]
    p = [100 * x / len(nf4) for x in v]
    L.append("| Lượt đúng mọi chỉ số | " + " | ".join(f"{x:.1f} % ({a}/{len(nf4)})" for x, a in zip(p, v)) + f" | {p[1] - p[0]:+.1f} | {p[3] - p[2]:+.1f} |")
    same = {x["id"]: x["output"] for x in nf4}
    L.append(f"\nCâu giống hệt từng chữ giữa NF4 và GGUF: {sum(x['output'] == same[x['id']] for x in gguf)}/{len(gguf)}")
    a, b = cols["NF4 cả hệ thống"], cols["GGUF cả hệ thống"]
    L += [f"\n{t}: " + ", ".join(sorted(k for k in a if ok(a[k]) == x and ok(b[k]) != x)) for t, x in (("NF4 đúng, GGUF sai", True), ("NF4 sai, GGUF đúng", False))]

    # OOD: hai bước với công cụ thật
    from services.assistant import engine  # noqa: F401
    j3 = {x["key"]: x for x in _phase3_answers()}
    old = ood_final(first_step(P3 / "job1.lora.jsonl"), lambda x: j3[prompt.dumps(x["messages"])]["output"])
    j2 = {x["id"]: x for x in load(P4 / "job2.gguf.jsonl")}
    new = ood_final(first_step(P4 / "job1.gguf.jsonl"), lambda x: j2[x["id"]]["output"])
    judged = {r["id"]: r for r in load(P3 / "ood_judged.jsonl") if r["model"] == "lora" and r["pipe"] == "system"}
    L += ["", "## OOD: 50 câu (chấm máy)", "", "| | NF4 cả hệ thống | GGUF cả hệ thống |", "|---|---|---|"]
    for nm, f in (("Lời gọi đúng nơi + ngày + công cụ", lambda r: r["machine"]["call_ok"]), ("Còn nội dung verifier bác", lambda r: bool(r["machine"]["ungrounded"])), ("Verifier đã thay câu", lambda r: r["replaced"])):
        L.append(f"| {nm} | {sum(f(r) for r in old.values())}/50 | {sum(f(r) for r in new.values())}/50 |")
    todo = []
    for i, r in new.items():
        same_judged = r["answer"] == judged[i]["answer"]
        todo.append(r | {"same_as_judged": same_judged, "verdict": judged[i]["verdict"] if same_judged else "", "nf4_answer": old[i]["answer"], "nf4_verdict_phase3": judged[i]["verdict"], "nf4_changed_by_patch": old[i]["answer"] != judged[i]["answer"]})
    dump(P4 / "ood_gguf_review.jsonl", todo)
    L.append(f"\nCâu trả lời trùng nguyên văn bản đã chấm tay ở Giai đoạn 3: {sum(x['same_as_judged'] for x in todo)}/50; còn lại phải đọc tay trong ood_gguf_review.jsonl")
    L += ["", "## Thời gian trên CPU (giây)", ""]
    for tag, nm in (("_c4", "4 lõi"), ("_c8", "8 lõi")):
        if (f := P4 / f"job2{tag}.gguf.jsonl").is_file():
            L.append(f"- {nm}: {latency(load(f))}")
    t = "\n".join(L)
    (P4 / "scores.md").write_text(t + "\n", encoding="utf-8", newline="\n")
    print(t)


def direct(tag: str) -> None:
    """Phương án A (tool_router_only): dùng lại lời gọi bước 1 đã sinh, câu cuối dựng bằng render.direct. Không cần GPU/CPU Modal."""
    import scripts.score_chat_eval as sc
    from scripts.chat_phase3 import OOD, machine
    from services.assistant import engine, guard

    rows, nf4 = sc.load(ROOT / "data/chat/v1/test.jsonl"), load(P3 / "gen_test_lora.jsonl")
    meta = {x["id"]: {k: v for k, v in x.items() if k != "output"} for x in nf4}
    full = {x["id"]: x["output"] for x in load(P4 / "job1.gguf.jsonl")}  # lượt trả lời: chữ của LLM bị bỏ qua ở phương án A
    cols, first = {"NF4 hai bước": sc.score(rows, sc.system(rows, nf4)), "NF4 phương án A": sc.score(rows, sc.system(rows, nf4, engine.ROUTER))}, {}
    for t in tag.split(","):
        nm, f = t.split("=")
        o = full | {x["id"]: x["output"] for x in load(P4 / f)}
        first[nm] = o
        cols[f"{nm} phương án A"] = sc.score(rows, sc.system(rows, [meta[i] | {"output": o["test:" + i]} for i in meta], engine.ROUTER))
    ok = lambda r: bool(r["tool"] and r.get("args", 1) and not r.get("halluc", 0) and r.get("refusal", 1) and r.get("safety", 1))  # noqa: E731
    L = ["| Test 150 hội thoại, 310 lượt | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m, nm in sc.NAMES.items():
        L.append(f"| {nm} | " + " | ".join(f"{100 * a / max(n, 1):.1f} % ({a}/{n})" for a, n in (sc._rate(s, m) for s in cols.values())) + " |")
    L.append("| Lượt đúng mọi chỉ số | " + " | ".join(f"{100 * (k := sum(map(ok, s.values()))) / len(s):.1f} % ({k}/{len(s)})" for s in cols.values()) + " |")
    for nm, s in cols.items():
        L.append(f"\n{nm}, câu bị verifier bác hoặc sai từ chối/cảnh báo: " + (", ".join(k for k, r in s.items() if r.get("halluc") or not r.get("refusal", 1) or not r.get("safety", 1)) or "không có"))
    for nm, o in first.items():
        out = []
        for x in ood_steps({k[4:]: v for k, v in o.items() if k.startswith("ood:")}):
            ask = x["row"]["question"]
            y = engine.compose(x["first"], x["results"], [ask])
            if "active_fire" in guard.intents(ask):
                y["answer"] = guard.EMERGENCY
            out.append({"id": x["id"], "question": ask, "expected_behavior": x["row"]["expected_behavior"], "calls": [(n, a) for n, a, _ in x["results"]], "answer": y["answer"], "warnings_added": y["warnings_added"],
                        "corrections": x["notes"], "llm_no_tool": "" if x["results"] else x["first"], "machine": machine(x["row"], {"results": x["results"], "answer": y["answer"]})})
        L.append(f"\nOOD {nm}: lời gọi đúng {sum(z['machine']['call_ok'] for z in out)}/{len(load(OOD))}, câu verifier còn bác: {[z['id'] for z in out if z['machine']['ungrounded']]}")
        dump(P4 / f"ood_direct_{nm}.jsonl", out)
    for f in ("step1_q4", "step1_q8"):
        if (p := P4 / f"{f}.gguf.jsonl").is_file():
            v = [r["sec"] for r in load(p)]
            L.append(f"\n{f}: n = {len(v)}, giây/lượt gọi công cụ p50 {q(v, .5):.2f}, p95 {q(v, .95):.2f}, dài nhất {max(v):.2f}; token sinh dài nhất {max(r['n_out'] for r in load(p))}")
    (P4 / "scores_direct.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


def latency(rows: list[dict], shard: int = 10) -> str:
    """Trọn một câu hỏi (gọi công cụ + diễn đạt). Câu đầu mỗi container bị đo với cache nạp sai ngày (lỗi của phép đo, không có khi phục vụ) nên bỏ."""
    v = [r for i, r in enumerate(rows) if i % shard]
    x = [r["sec"] for r in v]
    return (f"n = {len(v)}, p50 {q(x, .5):.1f}, p95 {q(x, .95):.1f}, dài nhất {max(x):.1f}; ≤ 10 s: {sum(z <= 10 for z in x)}/{len(x)}; riêng gọi công cụ p50 {q([r['sec1'] for r in v], .5):.1f}, p95 {q([r['sec1'] for r in v], .95):.1f}; "
            f"diễn đạt p50 {q([r['sec2'] for r in v], .5):.1f}, p95 {q([r['sec2'] for r in v], .95):.1f}; token trả lời p50 {q([r['n_out'] for r in v], .5)}, p95 {q([r['n_out'] for r in v], .95)}")


def _phase3_answers() -> list[dict]:
    from services.assistant import prompt

    a = {x["id"]: x["output"] for x in load(P3 / "job2.lora.jsonl")}
    return [{"key": prompt.dumps(x["messages"]), "output": a[x["id"]]} for x in load(P3 / "job2.jsonl") if x["model"] == "lora"]


def new20(url: str, f: Path) -> None:
    rows = [r for r in load(f) if r.get("question", "").strip()]
    if not rows:
        sys.exit(f"{f} chưa có câu nào: hai bạn điền `question` và `expected_behavior` trước.")
    out = []
    for r in rows:
        t0 = time.time()
        b = json.dumps({"messages": [{"role": "user", "content": r["question"]}]}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/chat", b, {"Content-Type": "application/json"})
        try:
            z = json.loads(urllib.request.urlopen(req, timeout=120).read())
        except urllib.error.HTTPError as e:  # quá giới hạn mỗi phút hoặc máy đang khởi động: đợi đúng thời gian máy chủ báo rồi hỏi lại một lần
            time.sleep(int(e.headers.get("Retry-After") or 15) + 1)
            z = json.loads(urllib.request.urlopen(req, timeout=120).read())
        out.append({k: r.get(k, "") for k in ("id", "author", "question", "expected_behavior")} | {"sec": round(time.time() - t0, 1), "answer": z["answer"], "replaced": z["replaced"], "corrections": z["corrections"],
                                                                                                    "warnings_added": z["warnings_added"], "evidence_card": z["evidence_card"], "ket_qua": "", "ly_do": ""})
        print(r["id"], out[-1]["sec"], "s")
        time.sleep(6)  # dưới giới hạn số câu mỗi phút của endpoint
    dump(P4 / "new20_results.jsonl", out)


def score20() -> None:
    from scripts.score_chat_eval import wilson

    r = load(P4 / "new20_results.jsonl")
    c = Counter(x["ket_qua"].strip().lower() for x in r if x["ket_qua"].strip())
    n = sum(c.values())
    lo, hi = wilson(c["dat"], n)
    print(f"Đã chấm {n}/{len(r)}: {dict(c)}; đạt {100 * c['dat'] / max(n, 1):.0f} % [{100 * lo:.0f}–{100 * hi:.0f}]; p50 {q([x['sec'] for x in r], .5):.1f} s, p95 {q([x['sec'] for x in r], .95):.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["job2", "collect", "direct", "new20", "score20"])
    ap.add_argument("--url", default=URL)
    ap.add_argument("--file", default=str(ROOT / "docs" / "chat" / "new20_questions.jsonl"))
    ap.add_argument("--gens", default="Q4=step1_q4.gguf.jsonl,Q8=step1_q8.gguf.jsonl")
    a = ap.parse_args()
    new20(a.url, Path(a.file)) if a.cmd == "new20" else direct(a.gens) if a.cmd == "direct" else {"job2": job2, "collect": collect, "score20": score20}[a.cmd]()
