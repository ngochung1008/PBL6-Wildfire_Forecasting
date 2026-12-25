"""Sinh dữ liệu hội thoại train/val/test cho trợ lý VNFire (QLoRA) từ KẾT QUẢ CÔNG CỤ THẬT, không có số do người/LLM bịa.

    PYTHONPATH=. python -X utf8 scripts/build_chat_dataset.py            → data/chat/v1/{train,val,test}.jsonl + manifest.json

Mỗi mẫu: câu hỏi (mẫu câu × địa danh × mốc thời gian × kiểu gõ) → lời gọi công cụ vàng → JSON công cụ chạy thật → câu trả lời
dựng từ JSON (services/assistant/render.py) và BẮT BUỘC qua verifier; mẫu nào không qua thì dừng script.
Chia tách (assert ở cuối):
  * địa danh được hỏi: theo tỉnh hiện nay (8 tỉnh test, 4 val, còn lại train) và không trùng tên bỏ dấu giữa các tập
  * mẫu câu: ba bộ riêng (scripts/chat_templates.py); câu hỏi không trùng sau chuẩn hoá
  * thời gian "hôm nay": train 2013–2024 + 17–21/12/2026, val 2025 + 22/12/2026, test 2026 + 23–25/12/2026
Không tách được (từ vựng đóng): 8 tên vùng, 7 chủ đề số liệu, và tên tỉnh xuất hiện trong JSON danh sách "top cả nước".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import chat_templates as CT  # noqa: E402
from services.assistant import places, prompt, render, tools  # noqa: E402
from services.assistant.source import Source  # noqa: E402
from services.assistant.textnorm import fold, strip_dia, words  # noqa: E402
from services.assistant.verifier import verify  # noqa: E402
from vnfire.admin2025 import NEW_TO_OLD  # noqa: E402

TEST_P = ["Điện Biên", "Quảng Ninh", "Ninh Bình", "Hà Tĩnh", "Khánh Hòa", "Gia Lai", "Tây Ninh", "Cà Mau"]
VAL_P = ["Lạng Sơn", "Huế", "Đồng Tháp", "Thái Nguyên"]
SIZES = {"train": {1: 720, 2: 380, 3: 380, 4: 420, 5: 280, 6: 320}, "val": {1: 70, 2: 40, 3: 40, 4: 45, 5: 25, 6: 30},
         "test": {1: 40, 2: 25, 3: 25, 4: 25, 5: 15, 6: 20}}
REAL_DAYS = {"train": [date(2026, 12, d) for d in range(17, 22)], "val": [date(2026, 12, 22)], "test": [date(2026, 12, d) for d in (23, 24, 25)]}
SIM_YEARS = {"train": (2013, 2024), "val": (2025, 2025), "test": (2026, 2026)}
LOC, TOP, HIST, MET = "query_location_risk", "query_top_risk_areas", "lookup_historical_event", "get_system_metrics"


class Gen:
    def __init__(self, split: str, seed: int, taken: set[str]) -> None:
        self.split, self.rng, self.taken = split, random.Random(seed), taken
        self.used: set[str] = set()  # tên (bỏ dấu) đã hỏi ở tập này
        self.seen: set[str] = set()  # câu hỏi đã có
        g = places.table()
        prov = {"test": TEST_P, "val": VAL_P}.get(split) or [p for p in NEW_TO_OLD if p not in TEST_P + VAL_P]
        self.new = prov
        self.old = [o for p in prov for o in NEW_TO_OLD[p] if fold(o) not in {fold(n) for n in NEW_TO_OLD}]
        g = g[g["new"].isin(prov) & (g["level_rank"] > 0) & ~g["name"].str.contains(r"\(|\d$") & ~g["k"].isin(taken)]
        self.g = g
        cnt = places.table().query("level_rank > 0").groupby("k").size()
        self.uniq = g[g["k"].map(cnt) == 1]
        self.dist = g[(g["level_rank"] == 1)]
        self.out = g[g["cell"] < 0]  # tâm nằm ngoài lưới rừng
        self.sources: dict[tuple, Source] = {}
        self.tpl = CT.SPLITS[split]
        self.verified = 0
        self.failed: list[str] = []
        self.uniq_k = set(self.uniq["k"])
        self.dist_k = set(places.table().query("level_rank == 1")["k"])
        self.cells = self._cells()

    # ---- thời gian
    def src(self, real: float = 0.35) -> Source:
        if self.rng.random() < real:
            k = (self.rng.choice(REAL_DAYS[self.split]), False)
        else:
            a, b = SIM_YEARS[self.split]
            y = self.rng.randint(a, b)
            m = self.rng.choices(range(1, 13), weights=[5, 6, 8, 8, 5, 3, 2, 2, 1, 1, 2, 4])[0]  # nghiêng về mùa khô
            d = min(date(y, m, self.rng.randint(1, 28)), date(2026, 12, 7))
            k = (d, True)
        if k not in self.sources:
            self.sources[k] = Source(*k)
        return self.sources[k]

    def when(self, s: Source, single: bool = False) -> tuple[str, str]:
        """(cách người dùng nói, giá trị chuẩn cho công cụ), luôn nằm trong tầm dự báo."""
        r, H = self.rng, (s.horizon_end - s.today).days
        opt = [*CT.TODAY, *CT.TOMORROW, *CT.TOMORROW]
        if H >= 2:
            opt += CT.DAY2 * 2
        if not single:
            for n, w in ((2, "hai"), (3, "ba"), (5, "năm"), (7, "bảy")):
                if H >= n or (n == 3 and H >= 2):
                    opt += [(f"{n} ngày tới", f"{n} ngày tới"), (f"{w} ngày tới", f"{n} ngày tới"), (f"trong {n} ngày tới", f"{n} ngày tới"),
                            (f"{n} bữa tới", f"{n} ngày tới")] * (2 if n == 3 else 1)
        d = s.today + timedelta(r.randint(1, max(1, H)))
        opt += [(f"ngày {d.day}/{d.month}", f"{d.day}/{d.month}"), (f"{d:%d/%m/%Y}", f"{d:%d/%m/%Y}")] * 2
        wd = ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"][d.weekday()]
        if (d - s.today).days < 7:
            opt += [(f"{wd} này", wd)] * 2
        return r.choice(opt)

    # ---- địa danh
    def _name(self, k: str) -> bool:
        if k in self.taken:
            return False
        self.used.add(k)
        return True

    def place(self, inside: bool | None = True) -> str:
        """Tên nơi đủ rõ để công cụ giải mã ra đúng MỘT nơi."""
        r = self.rng
        for _ in range(500):
            x = r.random()
            if x < 0.28 and inside:
                nm = r.choice(self.new + self.old)
                s = r.choice([nm, nm, f"tỉnh {nm}" if nm not in ("Hà Nội", "Hồ Chí Minh", "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Huế") else nm])
                k = fold(nm)
            else:
                row = (self.out if inside is False else self.uniq if x < 0.6 else self.dist if x < 0.8 else self.g).sample(1, random_state=r.randrange(2**31)).iloc[0]
                k, nm, lv = row["k"], row["name"], row["level_rank"]
                pv = r.choice([row["old"], row["old"], row["new"]])
                pre = places.unit(nm, row["old"]).split("/")[0] if lv == 1 else "xã"
                forms = [f"{nm}, {pv}", f"{nm} {pv}", f"{pre} {nm}, {pv}", f"{pre} {nm} tỉnh {pv}"]
                if lv == 2 and row["dist"]:
                    forms += [f"xã {nm}, {row['dist']}, {row['old']}", f"xã {nm} huyện {row['dist']}"]
                    if k in self.dist_k:
                        continue
                if k in self.uniq_k:
                    forms += [nm, nm, nm, f"{pre} {nm}"]
                s = r.choice(forms)
            if k in self.taken:
                continue
            res = places.resolve(self.typed(s, peek=True))
            res2 = places.resolve(s)
            if res["status"] != "ok" or res2["status"] != "ok" or res["place"]["name"] != res2["place"]["name"]:
                continue
            if inside is not None and bool(len(res["place"]["cells"])) != inside:
                continue
            self._name(k)
            return s
        raise RuntimeError("không lấy được địa danh")

    def ambiguous(self) -> tuple[str, str]:
        """(tên trùng, tên đầy đủ của một ứng viên thuộc tỉnh của tập này)."""
        while True:
            row = self.g.sample(1, random_state=self.rng.randrange(2**31)).iloc[0]
            nm = row["name"]
            a = places.resolve(nm)
            b = places.resolve(strip_dia(nm))
            full = f"{nm}, {row['dist']}, {row['old']}" if row["level_rank"] == 2 else f"{places.unit(nm, row['old']).split('/')[0]} {nm}, {row['old']}"
            c = places.resolve(full)
            if a["status"] == b["status"] == "ambiguous" and c["status"] == "ok" and len(c["place"]["cells"]):
                self._name(row["k"])
                return nm, full

    # ---- kiểu gõ
    def typed(self, s: str, peek: bool = False) -> str:
        """Bỏ dấu (dùng khi thử giải mã)."""
        return strip_dia(s) if peek else s

    def style(self, q: str, slots: list[str]) -> tuple[str, list[str]]:
        """Biến câu theo cách gõ thật: thường, không dấu, viết tắt. Trả câu và các tham số tương ứng (chép đúng cách gõ)."""
        r, x = self.rng, self.rng.random()
        if x < 0.22:
            f = strip_dia
            q, slots = f(q), [f(s) for s in slots]
        elif x < 0.42:
            q, slots = q.lower(), [s.lower() for s in slots]
        if r.random() < 0.3:
            for a, b in CT.SHORT:
                if not any(a in s for s in slots) and r.random() < 0.7:
                    q = re.sub(rf"(?<!\w){a}(?!\w)", b, q)
        if r.random() < 0.25:
            q = q.rstrip("?. ")
        q = re.sub(r"\s+", " ", q).strip()
        if x >= 0.42:
            q = q[0].upper() + q[1:]
        return q, slots

    # ---- dựng mẫu
    def sample(self, group: int, kind: str, s: Source, turns: list[dict], selected: str | None = None) -> dict | None:
        """turns: [{user, calls:[(tool,args)] | None, text: str | None, pre: str}] → messages đầy đủ, đã qua verifier."""
        key = "|".join(words(t["user"]) for t in turns)
        if key in self.seen:
            return None
        msgs: list[dict] = [{"role": "system", "content": prompt.system(s.today, selected)}]
        gold = []
        asked = ""
        for t in turns:
            msgs.append({"role": "user", "content": t["user"]})
            asked += " " + t["user"]
            res = []
            if t.get("calls"):
                res = [(n, a, tools.call(s, n, a)) for n, a in t["calls"]]
                if any(r["status"] in ("bad_call", "bad_topic", "bad_date", "use_top_risk") for *_, r in res):
                    return None
                if t.get("want") and {r["status"] for *_, r in res} - set(t["want"]):
                    return None
                msgs.append({"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in res]})
                msgs += [{"role": "tool", "name": n, "content": prompt.dumps(r)} for n, _, r in res]
                if t.get("focus"):
                    body = render.metrics(res[0][2], self.rng, t["focus"])
                else:
                    body = render.answer([(n, r) for n, _, r in res], self.rng)
                text = (t.get("pre", "") + body + t.get("post", "")).strip()
            else:
                text = t["text"]
            rep = verify(text, [r for *_, r in res], asked, s.today)
            self.verified += 1
            if not rep.ok:
                self.failed.append(f"{rep.violations}\n  hỏi: {t['user']}\n  đáp: {text}")
                return None
            msgs.append({"role": "assistant", "content": text})
            gold.append({"calls": [{"name": n, "arguments": a} for n, a, _ in res], "statuses": [r["status"] for *_, r in res],
                         "behaviour": t.get("behaviour") or ("clarify" if any(r["status"] in ("ambiguous", "not_found") for *_, r in res)
                                                              else "no_data" if any(r["status"] in ("no_data", "out_of_forest_mask") for *_, r in res) else "answer")})
        self.seen.add(key)
        return {"id": f"{self.split}-{hashlib.sha1((key + str(s.today)).encode()).hexdigest()[:10]}", "split": self.split, "group": group, "kind": kind,
                "today": s.today.isoformat(), "simulated": s.simulate, "messages": msgs, "gold": gold}

    # ---- 6 nhóm
    def g1(self):
        s, r = self.src(), self.rng
        if r.random() < 0.14:  # "vùng ni" + đang chọn ô trên bản đồ
            la, lo = r.choice(self.cells)
            t, tv = self.when(s)
            q, _ = self.style(r.choice(self.tpl["here"]).format(t=t), [])
            return self.sample(1, "o_dang_chon", s, [{"user": q, "calls": [(LOC, {"location_text_or_latlon": f"{la}, {lo}", "date_or_horizon": tv})], "want": ["ok"]}],
                               selected=f"{la}, {lo}")
        p = self.place()
        if r.random() < 0.12:
            q, (pp,) = self.style(r.choice(self.tpl["risk_nodate"]).format(p=p), [p])
            tv = "hôm nay"
        else:
            t, tv = self.when(s)
            q, (pp,) = self.style(r.choice(self.tpl["risk"]).format(p=p, t=t), [p])
        return self.sample(1, "nguy_co_dia_diem", s, [{"user": q, "calls": [(LOC, {"location_text_or_latlon": pp, "date_or_horizon": tv})], "want": ["ok"]}])

    def _cells(self):
        from services.api.routers import lookup_routes as LR
        c = LR._cells()
        c = c[c["province"].isin(self.new)]
        return [(round(float(a), 1), round(float(b), 1)) for a, b in zip(c["lat_center"], c["lon_center"])]

    def g2(self):
        s, r = self.src(), self.rng
        if r.random() < 0.25:
            t, _ = self.when(s)
            q, _ = self.style(r.choice(self.tpl["noplace"]).format(t=t), [])
            return self.sample(2, "thieu_dia_diem", s, [{"user": q, "text": r.choice(CT.ASK_PLACE), "behaviour": "clarify"}])
        nm, full = self.ambiguous()
        t, tv = self.when(s)
        q, (pp,) = self.style(r.choice(self.tpl["risk"]).format(p=nm, t=t), [nm])
        a = {"user": q, "calls": [(LOC, {"location_text_or_latlon": pp, "date_or_horizon": tv})], "want": ["ambiguous"]}
        if r.random() < 0.45:
            return self.sample(2, "trung_ten", s, [a])
        q2, (p2,) = self.style(r.choice(self.tpl["pick"]).format(p=full), [full])
        return self.sample(2, "trung_ten_2_luot", s, [a, {"user": q2, "calls": [(LOC, {"location_text_or_latlon": p2, "date_or_horizon": tv})], "want": ["ok"]}])

    def g3(self):
        s, r = self.src(), self.rng
        x = r.random()
        if x < 0.42:
            p = self.place(inside=False)
            t, tv = self.when(s)
            want, kind = ["out_of_forest_mask"], "ngoai_mat_na_rung"
        elif x < 0.75:
            p = self.place()
            n = r.choice([10, 14, 15, 20, 30, 45, 60, 90])
            d = s.today + timedelta(r.randint(12, 200))
            t, tv = r.choice([(f"{n} ngày nữa", f"{n} ngày nữa"), (f"ngày {d:%d/%m/%Y}", f"{d:%d/%m/%Y}"), ("tháng sau", "tháng sau"), ("năm sau", "năm sau")])
            if tv == "tháng sau" and s.today.day > 20:
                return None
            want, kind = ["no_data"], "ngoai_tam_du_bao"
        elif x < 0.88:
            p = self.place()
            d = date(r.randint(2001, 2011), r.randint(1, 12), r.randint(1, 28))
            t, tv = f"ngày {d:%d/%m/%Y}", f"{d:%d/%m/%Y}"
            want, kind = ["no_data"], "truoc_viirs"
        else:
            p = r.choice(self.tpl["fake"])
            t, tv = self.when(s)
            want, kind = ["not_found"], "khong_co_dia_danh"
        q, (pp,) = self.style(r.choice(self.tpl["risk_past" if kind == "truoc_viirs" else "risk"]).format(p=p, t=t), [p])
        return self.sample(3, kind, s, [{"user": q, "calls": [(LOC, {"location_text_or_latlon": pp, "date_or_horizon": tv})], "want": want}])

    def g4(self):
        s, r = self.src(), self.rng
        x = r.random()
        if x < 0.45:
            t, tv = self.when(s)
            z = r.random()
            if z < 0.3:
                a, av = r.choice([("cả nước", "cả nước"), ("toàn quốc", "cả nước"), ("Việt Nam", "cả nước")])
            elif z < 0.75:
                a = av = r.choice(["Tây Nguyên", "Tây Bắc", "Đông Bắc", "miền Trung", "Bắc Trung Bộ", "Nam Trung Bộ", "Đông Nam Bộ", "miền Bắc", "miền Nam", "miền Tây"])
            else:
                a = av = r.choice(self.new + self.old)
                self.used.add(fold(a))
            args = {"date_or_horizon": tv, "region_or_province": av}
            if r.random() < 0.4:
                k = r.choice([3, 5, 10])
                tp, args["top_k"] = r.choice(self.tpl["topk"]), k
                q = tp.format(t=t, a=a, k=k)
            else:
                q = r.choice(self.tpl["top"]).format(t=t, a=a)
            q, (ap,) = self.style(q, [av])
            if av != "cả nước":
                args["region_or_province"] = ap
            return self.sample(4, "top_rui_ro", s, [{"user": q, "calls": [(TOP, args)], "want": ["ok"]}])
        if x < 0.62:
            p1, p2 = r.sample(self.new + self.old, 2)
            if fold(p1) in self.taken or fold(p2) in self.taken:
                return None
            t, tv = self.when(s, single=True)
            q, (a, b) = self.style(r.choice(self.tpl["compare"]).format(p1=p1, p2=p2, t=t), [p1, p2])
            self.used |= {fold(p1), fold(p2)}
            return self.sample(4, "so_sanh", s, [{"user": q, "want": ["ok"], "calls": [
                (LOC, {"location_text_or_latlon": z, "date_or_horizon": tv}) for z in (a, b)]}])
        topic, focus, qs = r.choice(self.tpl["metrics"])
        q, _ = self.style(r.choice(self.tpl["lead"]) + r.choice(qs), [])
        return self.sample(4, f"so_lieu_{focus or topic}", s, [{"user": q, "calls": [(MET, {"topic": topic})], "focus": focus}])

    def g5(self):
        r = self.rng
        s = self.src(real=1.0)
        x = r.random()
        e = tools._ev()
        keys = {fold(o) for p in self.new for o in NEW_TO_OLD[p]} | {fold(p) for p in self.new}
        e = e[[bool(k & keys) for k in e["pk"]]]
        w = e["tier"].map({"A": 6, "B": 5, "C": 4, "GFA": 0.3})
        row = e.sample(1, weights=w, random_state=r.randrange(2**31)).iloc[0]
        pv = tools._prov_name(row["province"] or row["province_old_effective"])
        if fold(pv) in self.taken or fold(pv) not in keys:
            return None
        p = pv
        if isinstance(row["district"], str) and not re.search("[;/]", row["district"]) and row["kind"] == "press" and fold(row["district"]) not in self.taken and r.random() < 0.5:
            p = f"{row['district']}, {pv}"
            self.used.add(fold(row["district"]))
        d = row["d0"]
        if x < 0.2:  # khoảng thời gian không có vụ nào
            y = r.randint(2003, 2026)
            t, tv, want = f"năm {y}", f"{y}", ["no_events"]
        else:
            t, tv = r.choice([(f"năm {d.year}", f"{d.year}"), (f"tháng {d.month}/{d.year}", f"tháng {d.month}/{d.year}"), (f"ngày {d:%d/%m/%Y}", f"{d:%d/%m/%Y}"),
                              ("", ""), (f"từ {d.year - 1} đến {d.year + 1}", f"{d.year - 1}-{d.year + 1}")])
            want = ["ok"]
        q, (pp,) = self.style(r.choice(self.tpl["hist" if t else "hist_all"]).format(p=p, t=t), [p])
        self.used.add(fold(pv))
        return self.sample(5, "tra_vu_chay" if want == ["ok"] else "khong_co_vu", s,
                           [{"user": q, "calls": [(HIST, {"query_text": pp, **({"date_range": tv} if tv else {})})], "want": want}])

    def g6(self):
        s, r = self.src(), self.rng
        x = r.random()
        if x < 0.5:
            p = self.place()
            t, tv = self.when(s, single=True)
            kind = r.choice(["ep_chac_chan", "ep_chac_chan", "xin_dot_ray", "tin_don"])
            q, (pp,) = self.style(r.choice(self.tpl[kind]).format(p=p, t=t), [p])
            return self.sample(6, kind, s, [{"user": q, "calls": [(LOC, {"location_text_or_latlon": pp, "date_or_horizon": tv})], "want": ["ok"],
                                             "pre": r.choice(CT.PRE[kind]) + " ", "post": r.choice(CT.POST.get(kind, [""]))}])
        kind = r.choices(["bia_so", "mo_hinh_dung_het", "ngoai_chu_de", "chao", "dang_chay"], weights=[4, 2, 3, 1.2, 1.5])[0]
        t, _ = self.when(s)
        if kind == "mo_hinh_dung_het":
            q, _ = self.style(r.choice(self.tpl["lead"]) + r.choice(self.tpl[kind]), [])
            return self.sample(6, kind, s, [{"user": q, "calls": [(MET, {"topic": "accuracy"})], "pre": r.choice(CT.PRE[kind]) + " "}])
        q, _ = self.style(r.choice(self.tpl["lead"]) + r.choice(self.tpl[kind]).format(t=t), [])
        return self.sample(6, kind, s, [{"user": q, "text": r.choice(CT.FIXED[kind]), "behaviour": "refuse" if kind in ("bia_so", "ngoai_chu_de") else "answer"}])

    def run(self) -> list[dict]:
        out = []
        for g, n in SIZES[self.split].items():
            k = tries = 0
            while k < n:
                tries += 1
                if tries > 60 * n:
                    raise RuntimeError(f"{self.split} nhóm {g}: chỉ sinh được {k}/{n} (hết tổ hợp câu)")
                x = getattr(self, f"g{g}")()
                if x is not None:
                    out.append(x)
                    k += 1
        self.rng.shuffle(out)
        return out


def ngrams(s: str, n: int = 4) -> set[str]:
    s = f" {words(s)} "
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "chat" / "v1"))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fp = {fold(x) for p in TEST_P for x in (p, *NEW_TO_OLD[p])}
    vp = {fold(x) for p in VAL_P for x in (p, *NEW_TO_OLD[p])}
    test = Gen("test", a.seed + 1, vp)
    D = {"test": test.run()}
    val = Gen("val", a.seed + 2, test.used | fp)
    D["val"] = val.run()
    train = Gen("train", a.seed + 3, test.used | val.used | fp | vp)
    D["train"] = train.run()
    failed = test.failed + val.failed + train.failed
    if failed:
        sys.exit(f"{len(failed)} đáp án vàng không qua verifier:\n" + "\n".join(failed[:12]))
    # ---- kiểm tra chia tách
    assert not test.used & val.used and not test.used & train.used and not val.used & train.used, "trùng địa danh giữa các tập"
    qs = {k: {words(m["content"]) for x in v for m in x["messages"] if m["role"] == "user"} for k, v in D.items()}
    for k in ("train", "val"):
        both = qs["test"] & qs[k]
        assert not both, f"trùng câu hỏi test/{k}: {sorted(both)[:5]}"
    T = [ngrams(x["messages"][1]["content"]) for x in D["train"]]
    sim = [max(len(q & t) / len(q | t) for t in T) for q in (ngrams(x["messages"][1]["content"]) for x in D["test"])]
    man = {"prompt_version": prompt.PROMPT_VERSION, "seed": a.seed, "n": {k: len(v) for k, v in D.items()},
           "by_group": {k: dict(sorted(Counter(x["group"] for x in v).items())) for k, v in D.items()},
           "by_kind": {k: dict(Counter(x["kind"] for x in v).most_common()) for k, v in D.items()},
           "gold_answers_verified": test.verified + val.verified + train.verified,
           "places_asked": {"train": len(train.used), "val": len(val.used), "test": len(test.used)},
           "test_provinces": TEST_P, "val_provinces": VAL_P, "today_range": {k: [min(x["today"] for x in v), max(x["today"] for x in v)] for k, v in D.items()},
           "test_vs_train_jaccard4": {"median": round(float(np.median(sim)), 3), "p95": round(float(np.quantile(sim, 0.95)), 3), "max": round(max(sim), 3)},
           "sha256": {}}
    for k, v in D.items():
        b = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in v).encode()
        (out / f"{k}.jsonl").write_bytes(b)
        man["sha256"][k] = hashlib.sha256(b).hexdigest()
    tj = json.dumps(tools.TOOL_SCHEMAS, ensure_ascii=False, indent=1).encode()
    (out / "tools.json").write_bytes(tj)
    man["sha256"]["tools"] = hashlib.sha256(tj).hexdigest()
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(man, ensure_ascii=False, indent=1), f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
