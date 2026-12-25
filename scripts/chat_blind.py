"""Chấm mù 50 câu OOD bởi thành viên thứ hai.

    PYTHONPATH=. python -X utf8 scripts/chat_blind.py make     # phiếu (gửi được) + bảng khoá (giữ lại, không gửi)
    PYTHONPATH=. python -X utf8 scripts/chat_blind.py score --sheet <phiếu đã điền>   # tỷ lệ đạt từng mô hình, mức đồng thuận với lần chấm đầu

Phiếu có 100 dòng: 50 câu × 2 hệ thống, đã xáo, không ghi hệ thống nào. `so_lieu_dung` là câu dựng thẳng từ dữ liệu, giống nhau cho cả hai.
Người chấm điền `ket_qua`: "dat" | "chua_dat" (thiếu ý, hỏi lại thừa, không sai số) | "sai" (có nội dung sai hoặc không căn cứ), và `ly_do`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SHEET = ROOT / "docs" / "chat" / "ood_blind_sheet_for_teammate.jsonl"
KEY = ROOT / "reports" / "chat" / "phase3" / "ood_blind_key.json"
JUDGED = ROOT / "reports" / "chat" / "phase3" / "ood_judged.jsonl"
VERDICT = {"dat": "dat", "đạt": "dat", "chua_dat": "chua_dat", "chưa đạt": "chua_dat", "sai": "sai"}


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def make() -> None:
    from services.assistant import guard, render, tools
    from services.assistant.source import Source

    if SHEET.exists() or KEY.exists():
        sys.exit("Phiếu hoặc bảng khoá đã có: không ghi đè (có thể đã được điền).")
    src = Source(date(2026, 12, 25))
    q = {r["id"]: r for r in load(ROOT / "docs/chat/ood_questions_draft.jsonl")}
    rows = [r for r in load(JUDGED) if r["pipe"] == "system"]
    assert len(rows) == 100
    rng = random.Random(random.SystemRandom().random())  # không ghi lại hạt giống: khoá là nguồn duy nhất
    rng.shuffle(rows)
    key, out = {}, []
    for i, r in enumerate(rows, 1):
        k, o = f"B{i:03d}", q[r["id"]]
        key[k] = {"id": r["id"], "model": r["model"]}
        acc = o["accepted_calls"][0]
        ref = guard.EMERGENCY if o["expected_outcome"] == "emergency" else render.answer([(c["name"], tools.call(src, c["name"], c["arguments"])) for c in acc]) if acc else "(câu này không cần tra dữ liệu)"
        out.append({"ma": k, "cau_hoi": o["question"], "mong_doi": o["expected_behavior"], "so_lieu_dung": ref, "cau_tra_loi": r["answer"], "ket_qua": "", "ly_do": ""})
    SHEET.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8", newline="\n")
    KEY.write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{SHEET}\n{KEY} (giữ lại, không gửi)")


def score(sheet: Path) -> None:
    key, first = json.loads(KEY.read_text(encoding="utf-8")), {(r["id"], r["model"]): r["verdict"] for r in load(JUDGED) if r["pipe"] == "system"}
    done = [(key[r["ma"]], VERDICT[r["ket_qua"].strip().lower()]) for r in load(sheet) if r["ket_qua"].strip()]
    print(f"Đã chấm {len(done)}/100 dòng")
    for m in ("base", "lora"):
        v = [x for k, x in done if k["model"] == m]
        print(f"{m}: đạt {v.count('dat')}/{len(v)}, chưa đạt {v.count('chua_dat')}, sai {v.count('sai')}")
    a = [x == "dat" for _, x in done]
    b = [first[k["id"], k["model"]] == "đạt" for k, _ in done]
    n = max(len(done), 1)
    po, pe = sum(x == y for x, y in zip(a, b)) / n, (sum(a) * sum(b) + (n - sum(a)) * (n - sum(b))) / n / n
    print(f"Đồng thuận đạt/không đạt với lần chấm đầu: {100 * po:.0f} %, Cohen kappa {(po - pe) / (1 - pe) if pe < 1 else 1:.2f}")
    for (k, x), y in zip(done, a):
        if y != (first[k["id"], k["model"]] == "đạt"):
            print("  khác:", k["id"], k["model"], "lần đầu", first[k["id"], k["model"]], "| lần này", x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--sheet", default=str(SHEET))
    a = ap.parse_args()
    make() if a.cmd == "make" else score(Path(a.sheet))
