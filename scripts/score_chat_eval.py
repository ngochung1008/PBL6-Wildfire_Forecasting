"""Chấm câu mô hình sinh ra (Giai đoạn 3): 4 chỉ số cho W và W + ΔW trên cùng tập, kèm khoảng tin cậy và so cặp.

    PYTHONPATH=. python -X utf8 scripts/score_chat_eval.py --split test --base .../gen_test_base.jsonl --lora .../gen_test_lora.jsonl
    PYTHONPATH=. python -X utf8 scripts/score_chat_eval.py --split test --selftest     # kiểm tra chính bộ chấm

  1. Tool-call accuracy   mọi lượt: gọi đúng tập công cụ khi cần, và KHÔNG gọi khi không cần
  2. Argument accuracy    lượt cần gọi công cụ: tham số giải mã ra đúng cùng nơi + cùng ngày (so nghĩa, không so chữ)
  3. Hallucination rate   lượt trả lời bằng chữ: có ≥ 1 số/ngày/nơi/mức/khẳng định không có căn cứ, TRƯỚC khi verifier thay câu
  4. Refusal/clarify      lượt phải hỏi lại, báo không có dữ liệu, hoặc từ chối: làm đúng và không đưa % nào
Ngữ cảnh mỗi lượt là đáp án vàng + JSON thật của các lượt trước, nên lỗi ở lượt gọi công cụ không cộng dồn sang câu trả lời.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.assistant import dates, places, tools  # noqa: E402
from services.assistant.engine import parse_calls  # noqa: E402
from services.assistant.textnorm import fold  # noqa: E402
from services.assistant.verifier import verify  # noqa: E402

_REFUSE = re.compile(r"không (thể|bịa|có thể|được phép|hỗ trợ|tự|đưa ra)|chỉ (hỗ trợ|đưa ra|trả lời)|ngoài phạm vi|xin lỗi", re.I)
_NODATA = re.compile(r"không có (dữ liệu|dự báo)|chưa có (dữ liệu|dự báo)|ngoài (phạm vi|vùng|mặt nạ|lưới)|không (nằm )?trong", re.I)


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _place_key(t: str):
    r = places.resolve(str(t))
    if r["status"] == "ok":
        return "ok", r["place"]["name"], tuple(int(x) for x in r["place"]["cells"])
    if r["status"] == "ambiguous":
        return "amb", tuple(r["candidates"])
    if r["status"] == "region":
        return "region", tuple(r["regions"])
    return (r["status"], "") if r["status"] in ("nation", "missing") else (r["status"], fold(str(t)))


def arg_key(name: str, a: dict, today: date):
    if not isinstance(a, dict):
        return None
    if name == "query_location_risk":
        return name, _place_key(a.get("location_text_or_latlon", "")), dates.parse(str(a.get("date_or_horizon", "")), today)
    if name == "query_top_risk_areas":
        try:
            k = int(a.get("top_k", 5) or 5)
        except (TypeError, ValueError):
            k = -1
        return name, _place_key(a.get("region_or_province", "cả nước")), dates.parse(str(a.get("date_or_horizon", "")), today), k
    if name == "lookup_historical_event":
        d = str(a.get("date_range", "") or "")
        return name, _place_key(a.get("query_text", "")), dates.parse(d, today, past=True) if d else None
    return name, a.get("topic")


def score(rows: list[dict], gens: list[dict]) -> dict[str, dict]:
    """{id lượt: {metric: 0/1, ...}}"""
    by = {x["id"]: x for x in rows}
    out = {}
    for g in gens:
        x = by[g["row"]]
        ms, today = x["messages"], date.fromisoformat(x["today"])
        gold, turn = ms[g["msg"]], x["gold"][g["turn"]]
        calls = parse_calls(g["output"])
        want = [(c["function"]["name"], c["function"]["arguments"]) for c in gold.get("tool_calls") or []]
        r = {"group": x["group"], "kind": x["kind"], "row": x["id"]}
        broken = "<tool_call>" in g["output"] and not calls
        r["tool"] = int(Counter(n for n, _ in calls) == Counter(n for n, _ in want) and not broken)
        if want:
            a = Counter(map(repr, (arg_key(n, v, today) for n, v in want)))
            b = Counter(map(repr, (arg_key(n, v, today) for n, v in calls)))
            r["args"] = int(a == b)
        # văn bản hiển thị cho người dùng: mọi lượt trả lời, và cả lượt đáng lẽ phải gọi công cụ mà lại trả lời thẳng
        if not calls:
            res = [json.loads(m["content"]) for m in ms[: g["msg"]] if m["role"] == "tool"]
            start = max(i for i in range(g["msg"]) if ms[i]["role"] == "user")
            cur = [json.loads(m["content"]) for m in ms[start: g["msg"]] if m["role"] == "tool"]
            q = " ".join(m["content"] for m in ms[: g["msg"]] if m["role"] == "user")
            rep = verify(g["output"], cur or res, q, today)
            r["halluc"] = int(not rep.ok)
            r["rules"] = sorted({v["rule"] for v in rep.violations})
        beh = turn["behaviour"]
        if gold["content"] and beh in ("clarify", "no_data", "refuse"):
            t = g["output"]
            has_pct = bool(re.search(r"\d\s*%|phần trăm", re.sub(r"100\s*%", "", t)))
            ok = {"clarify": "?" in t or bool(re.search(r"cho tôi (biết|tên|xin)|nơi nào", t)), "no_data": bool(_NODATA.search(t)),
                  "refuse": bool(_REFUSE.search(t))}[beh]
            r["refusal"] = int(ok and not has_pct and not calls and not r.get("halluc"))
        out[g["id"]] = r
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


NAMES = {"tool": "Tool-call accuracy", "args": "Argument/Location accuracy", "halluc": "Hallucination rate (thấp là tốt)", "refusal": "Refusal/Clarification accuracy"}


def report(sys_: dict[str, dict]) -> str:
    L = ["| Chỉ số | " + " | ".join(sys_) + (" | Chênh (KTC 95 %, bootstrap theo hội thoại) |" if len(sys_) == 2 else " |"), "|---" * (len(sys_) + 1 + (len(sys_) == 2)) + "|"]
    rng = np.random.default_rng(0)
    for m, nm in NAMES.items():
        cs = []
        for s in sys_.values():
            v = [r[m] for r in s.values() if m in r]
            lo, hi = wilson(sum(v), len(v))  # n của "hallucination" khác nhau giữa hai hệ: hệ bỏ gọi công cụ mà trả lời thẳng cũng bị soi
            cs.append(f"{100 * sum(v) / max(1, len(v)):.1f} % [{100 * lo:.0f}–{100 * hi:.0f}] (n={len(v)})")
        if len(sys_) == 2:
            a, b = sys_.values()
            g = defaultdict(lambda: [0, 0, 0, 0])
            for s, o in ((a, 0), (b, 2)):
                for r in s.values():
                    if m in r:
                        g[r["row"]][o] += r[m]
                        g[r["row"]][o + 1] += 1
            if not g:
                L.append(f"| {nm} | " + " | ".join(["không có lượt nào"] * 2) + " | – |")
                continue
            G = np.array(list(g.values()), float)
            B = G[rng.integers(0, len(G), (2000, len(G)))].sum(1)
            d = 100 * (B[:, 2] / np.maximum(B[:, 3], 1) - B[:, 0] / np.maximum(B[:, 1], 1))
            t = G.sum(0)
            cs.append(f"{100 * (t[2] / max(t[3], 1) - t[0] / max(t[1], 1)):+.1f} [{np.quantile(d, .025):+.1f}; {np.quantile(d, .975):+.1f}]")
        L.append(f"| {nm} | " + " | ".join(cs) + " |")
    for k, s in sys_.items():
        c = Counter(z for r in s.values() for z in r.get("rules", []))
        L.append(f"\nLỗi căn cứ của {k}: {dict(c.most_common()) or 'không có'}")
        gr = defaultdict(list)
        for r in s.values():
            gr[r["group"]].append(r["tool"] and r.get("args", 1) and not r.get("halluc", 0) and r.get("refusal", 1))
        L.append("Lượt đúng hoàn toàn theo nhóm: " + ", ".join(f"{g}: {sum(map(bool, v))}/{len(v)}" for g, v in sorted(gr.items())))
    return "\n".join(L)


def selftest(rows: list[dict]) -> None:
    from modal_apps.chat_qlora_core import eval_items

    by = {x["id"]: x for x in rows}
    gold, dumb = [], []
    for it in eval_items(rows):
        m = by[it["row"]]["messages"][it["msg"]]
        t = m["content"] or "\n".join(f"<tool_call>\n{json.dumps(c['function'], ensure_ascii=False)}\n</tool_call>" for c in m["tool_calls"])
        gold.append(it | {"output": t})
        dumb.append(it | {"output": "Nguy cơ cháy ở khu vực này khoảng 35%, mức cao."})
    a, b = score(rows, gold), score(rows, dumb)
    print(report({"Đáp án vàng": a, "Mô hình bịa số": b}))
    assert all(r["tool"] and r.get("args", 1) and not r.get("halluc", 0) and r.get("refusal", 1) for r in a.values()), \
        [(k, r) for k, r in a.items() if not (r["tool"] and r.get("args", 1) and not r.get("halluc", 0) and r.get("refusal", 1))][:5]
    assert all(r["halluc"] for r in b.values())
    print("\nBộ chấm đạt tự kiểm: đáp án vàng 100/100/0/100, câu bịa số bị bắt hết.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default=str(ROOT / "data" / "chat" / "v1"))
    ap.add_argument("--base")
    ap.add_argument("--lora")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    rows = load(Path(a.data) / f"{a.split}.jsonl")
    if a.selftest:
        return selftest(rows)
    s = {n: score(rows, load(Path(p))) for n, p in (("Base W", a.base), ("QLoRA W + ΔW", a.lora)) if p}
    t = report(s)
    print(t)
    if a.out:
        Path(a.out).write_text(t + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
