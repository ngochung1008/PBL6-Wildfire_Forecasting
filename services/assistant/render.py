"""Câu trả lời CHUẨN dựng thẳng từ JSON của công cụ (không qua LLM).

Hai việc: (1) câu thay thế khi verifier bác câu của LLM; (2) đáp án vàng khi sinh dữ liệu huấn luyện (rng chọn cách diễn
đạt, nội dung không đổi). Quy ước để verifier kiểm được: ngày / tên nơi đứng TRƯỚC con số của nó trong cùng một câu.
"""
from __future__ import annotations

import random
import re
from datetime import date
from typing import Any

from services.assistant.textnorm import fold, words

DEFAULT = random.Random(0)
_WD = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"]


def num(x: Any) -> str:
    """2793 → '2.793'; 19.0 → '19'; 13.9 → '13,9'."""
    if isinstance(x, str):
        return x
    if isinstance(x, float) and not x.is_integer():
        return f"{x:g}".replace(".", ",")
    return f"{int(x):,}".replace(",", ".")


def pc(x: Any) -> str:
    return "dưới 0,1%" if x == "<0.1" else f"{num(x)}%"


def dm(s: str, year: bool = False) -> str:
    d = date.fromisoformat(s)
    return f"{d:%d/%m/%Y}" if year else f"{d:%d/%m}"


def _pick(rng: random.Random | None, *xs: str) -> str:
    return xs[0] if rng is None else rng.choice(xs)


def _loc(l: dict) -> str:
    return l["name"]


def _hot(r: dict, d: dict) -> str:
    return f", cao nhất ở khu vực {d['hottest']}" if d.get("hottest") and d["hottest"] != r["location"]["name"] else ""


def _tail(r: dict, rng) -> str:
    if r["kind"] == "hindcast":
        return "Đây là điểm mô hình tính lại cho ngày đã qua, không phải xác nhận có cháy."
    a = dm(r["as_of"])
    return _pick(rng, f"Theo bản tin ngày {a}; đây là xác suất, không phải khẳng định chắc chắn.",
                 f"Số liệu từ bản tin {a}, mô hình {r['model']}. Đây là xác suất chứ không phải lời khẳng định sẽ cháy hay không.",
                 f"Dự báo phát hành ngày {a}. Xác suất thấp không có nghĩa là không thể cháy, nên vẫn cần cẩn thận với lửa.")


def location(r: dict, rng=None) -> str:
    l, days = r["location"], r["days"]
    area = r["n_cells"] > 1
    s = []
    if len(days) == 1:
        d = days[0]
        where, dt = _hot(r, d), dm(d["date"], r["kind"] == "hindcast")
        cmp_ = f"vượt ngưỡng cảnh báo {pc(d['threshold_pct'])}" if d["alert"] else f"dưới ngưỡng cảnh báo {pc(d['threshold_pct'])}"
        s.append(_pick(rng, f"{_loc(l)}, ngày {dt}: nguy cơ {d['risk']}{where}, xác suất cháy rừng {pc(d['p_pct'])}, {cmp_}.",
                       f"Ngày {dt}, {_loc(l)} có nguy cơ {d['risk']}{where}: xác suất cháy rừng {pc(d['p_pct'])}, {cmp_}.",
                       f"{'Mô hình tính cho' if r['kind'] == 'hindcast' else 'Dự báo'} ngày {dt}, {_loc(l)}: xác suất cháy rừng {pc(d['p_pct'])}{where}, nguy cơ {d['risk']}, {cmp_}."))
        extra = f"Xếp hạng {num(d['rank'])}/{num(r['total_cells'])} ô rừng cả nước (số càng nhỏ càng rủi ro)."
        if area and d.get("alert_cells"):
            extra += f" Có {num(d['alert_cells'])} trong {num(r['n_cells'])} ô của khu vực vượt ngưỡng."
        if rng is None or rng.random() < 0.7:
            s.append(extra)
    else:
        head = _pick(rng, f"{_loc(l)}, từ {dm(days[0]['date'])} đến {dm(days[-1]['date'])}:", f"Dự báo {_loc(l)} từng ngày:")
        rows = [f"- {dm(d['date'])}: {pc(d['p_pct'])}, nguy cơ {d['risk']}" + (f", {num(d['alert_cells'])} ô vượt ngưỡng" if d.get("alert_cells") else "")
                for d in days]
        s.append(head + "\n" + "\n".join(rows) + "\n")
        n = sum(d["alert"] for d in days)
        s.append("Không ngày nào vượt ngưỡng cảnh báo." if not n else "Các ngày này đều vượt ngưỡng cảnh báo." if n == len(days)
                 else "Ngày vượt ngưỡng cảnh báo: " + ", ".join(dm(d["date"]) for d in days if d["alert"]) + ".")
        if area:
            s.append("Mỗi con số là ô có xác suất cao nhất trong khu vực.")
    if w := r.get("weather_before"):
        s.append(f"Thời tiết ngày {dm(w['date'])}: FWI {num(w['fwi'])}, {num(w['dry_days'])} ngày liền không mưa, độ ẩm thấp nhất {pc(w['rh_min'])}.")
    if l.get("note") and l["level"] != "tỉnh":
        s.append(l["note"])
    if r.get("note") and r["kind"] == "forecast":
        s.append(r["note"])
    s.append(_tail(r, rng))
    return " ".join(s).replace("\n ", "\n")


def top(r: dict, rng=None) -> str:
    one = r["from"] == r["to"]
    when = f"ngày {dm(r['from'])}" if one else f"từ {dm(r['from'])} đến {dm(r['to'])}"
    area = "cả nước" if r["area"] == "cả nước" else r["area"]
    s = [_pick(rng, f"Các ô rừng nguy cơ cao nhất {area}, {when}:", f"{when[0].upper() + when[1:]}, những nơi nguy cơ cao nhất ({area}):",
               f"Khu vực đáng chú ý nhất {area}, {when}:")]
    rows = [f"{t['no']}. {t['near']} ({num(t['lat'])}; {num(t['lon'])})" + ("" if one else f", ngày {dm(t['date'])}") + f": {pc(t['p_pct'])}, {t['risk']}"
            for t in r["top_cells"]]
    s.append("\n" + "\n".join(rows) + "\n")
    a = r["alert_cells"]
    s.append(f"Tổng cộng {num(a)} trong {num(r['n_cells'])} ô vượt ngưỡng cảnh báo." if a else f"Không ô nào trong {num(r['n_cells'])} ô vượt ngưỡng cảnh báo.")
    if tp := r.get("top_provinces"):
        s.append("Theo tỉnh: " + "; ".join(f"{p['province']} cao nhất {pc(p['max_p_pct'])}" for p in tp) + ".")
    if r.get("note"):
        s.append(r["note"])
    s.append(_tail(r, rng))
    return " ".join(s).replace(" \n", "\n").replace("\n ", "\n")


def events(r: dict, rng=None) -> str:
    if r["status"] == "no_events":
        s = _pick(rng, f"Danh mục VNFire không có vụ cháy nào khớp với \"{r['query']}\"", f"Tôi không tìm thấy vụ nào về \"{r['query']}\" trong danh mục")
        if r.get("from"):
            s += f" (từ {dm(r['from'], True)} đến {dm(r['to'], True)})"
        return s + ". Điều này không có nghĩa là không có cháy, chỉ là chưa được ghi nhận trong danh mục." + (f" {r['satellite_note']}" if r.get("satellite_note") else "")
    n = len(r["events"])
    head = _pick(rng, f"Danh mục có {num(r['total'])} vụ khớp với \"{r['query']}\"", f"Tìm thấy {num(r['total'])} vụ liên quan tới \"{r['query']}\"")
    s = [head + (", dưới đây là các vụ xếp theo độ tin cậy của nguồn:" if r["total"] > n else ":")]
    for e in r["events"]:
        x = f"- {dm(e['date'], True)}: {e['place']}" + (f" ({e['province']})" if e.get("province") and e["province"] not in e["place"] else "")
        x += f", nhóm {e['tier']}"
        if e.get("area_ha"):
            x += f", khoảng {num(e['area_ha'])} ha"
        x += f"; {e['satellite']}."
        if e.get("date_note"):
            x += f" {e['date_note']}."
        s.append(x)
    s.append("Nhóm " + "; nhóm ".join(f"{t}: {m}" for t, m in r["tier_meaning"].items()) + ".")
    if r.get("satellite_note"):
        s.append(r["satellite_note"])
    return "\n".join(s)


def metrics(r: dict, rng=None, focus: str | None = None) -> str:
    t = r["topic"]
    if t == "definitions":
        ks = [focus] if focus else ["viirs_cell", "press_event", "probability", "alert"]
        return " ".join(r[k] for k in ks)
    per = f"Trên tập kiểm tra {dm(r['test_from'], True)} đến {dm(r['test_to'], True)} ({num(r['test_days'])} ngày)" if "test_days" in r else ""
    if t == "overview":
        return (f"VNFire dùng mô hình {r['model']} ({r['type']}), dự báo {r['lead_days']} ngày cho {num(r['grid_cells'])} ô rừng, mỗi ô khoảng {r['cell_km']} km. "
                f"Mô hình học dữ liệu {r['train']}. {per}, PR-AUC là {num(r['pr_auc'])}. Ngưỡng cảnh báo là {pc(r['alert_threshold_pct'])}. {r['limits']}")
    if t == "accuracy":
        a = (f"{per}, trong các ô được cảnh báo có {pc(r['precision_pct'])} thật sự có điểm nhiệt rừng (precision), và hệ thống báo trước được "
             f"{pc(r['recall_pct'])} số ô cháy (recall); F1 là {pc(r['f1_pct'])}.")
        b = f"PR-AUC là {num(r['pr_auc'])}, so với {num(r['pr_auc_climatology'])} nếu chỉ dựa vào lịch sử cháy và {num(r['pr_auc_random'])} nếu chọn ngẫu nhiên."
        c = _pick(rng, "Vì vậy nên coi cảnh báo là gợi ý ưu tiên tuần tra, không phải khẳng định có cháy.", "Tức là vẫn còn báo nhầm và bỏ sót khá nhiều.")
        return f"{a} {b} {c}"
    if t == "thresholds":
        x = "; ".join(f"{p['name']} dùng ngưỡng {pc(p['threshold_pct'])}, precision {pc(p['precision_pct'])}, recall {pc(p['recall_pct'])}, "
                      f"khoảng {num(p['alert_cells_per_day'])} ô/ngày ({p['use']})" for p in r["points"])
        return f"{per}: {x}. Hạ ngưỡng thì bắt được nhiều cháy hơn nhưng cũng báo nhầm nhiều hơn."
    if t == "kiemlam":
        rows = r["same_area"][:1] if rng is None or rng.random() < 0.5 else r["same_area"]
        x = "; ".join(f"{k['level']} ({num(k['cells_per_day'])} ô/ngày) Kiểm lâm mô phỏng bắt được {pc(k['kiemlam_recall_pct'])} số ô cháy, VNFire bắt được {pc(k['vnfire_recall_pct'])}"
                      f" và chỉ cần {num(k['vnfire_cells_to_match'])} ô/ngày để bằng" for k in rows)
        return f"{per}, khi cảnh báo cùng diện tích: {x}. Lưu ý: đây là {r['baseline'][0].upper() + r['baseline'][1:]}."
    if t == "regions":
        g = r["regions"]
        return (f"{per}, {r['metric']}: " + "; ".join(f"{x['region']} {pc(x['recall_pct'])}" for x in g) + f". Mô hình bắt tốt nhất ở {g[0]['region']} và kém nhất ở {g[-1]['region']}.")
    return (f"Với {r['n_events']} vụ cháy có báo chí đưa tin ({r['period']}), ô tốt nhất trong 3x3 ô quanh vụ cháy có hạng trung vị ở top {pc(r['median_rank_pct_best3x3'])}, "
            f"trong khi chọn ngẫu nhiên là {pc(r['random_median_rank_pct'])}. Có {r['in_top5pct']} vụ nằm trong top 5% và {r['in_top10pct']} vụ trong top 10%. "
            "Nghĩa là với các vụ lên báo, mô hình chưa tốt hơn chọn ngẫu nhiên.")


def problem(r: dict, rng=None) -> str:
    st = r["status"]
    if st == "ambiguous":
        c = r["candidates"]
        more = f" (tổng cộng {r['n_matches']} nơi trùng tên)" if r["n_matches"] > len(c) else ""
        return _pick(rng, f"Có nhiều nơi tên \"{r['query']}\"{more}. Bạn muốn hỏi nơi nào?", f"\"{r['query']}\" là tên của nhiều địa phương{more}, bạn cho tôi biết rõ nơi nào nhé?") \
            + "\n" + "\n".join(f"- {x}" for x in c)
    if st == "out_of_forest_mask":
        n = r["nearest_forest_cell"]
        return (_pick(rng, f"{r['location']['name']} nằm ngoài vùng rừng mà VNFire theo dõi, nên không có dự báo (không có nghĩa là nguy cơ bằng không).",
                      f"Tôi không có dự báo cho {r['location']['name']} vì nơi này nằm ngoài mặt nạ rừng của hệ thống.")
                + f" Ô rừng gần nhất ở khu vực {n['near']} ({num(n['lat'])}; {num(n['lon'])}), cách khoảng {num(n['distance_km'])} km. "
                + _pick(rng, "Bạn có muốn xem dự báo của ô đó không?", "Nếu cần, tôi có thể tra ô rừng đó."))
    if st == "no_data":
        w = r.get("location", {}).get("name") or r.get("area")
        return (f"Không có dữ liệu{f' cho {w}' if w else ''} ở thời gian này. {r['message']} "
                + _pick(rng, "Tôi không đưa ra con số khi không có dữ liệu.", "Vì vậy tôi không thể đưa ra xác suất.", "Bạn chọn một ngày khác trong phạm vi này nhé."))
    if st == "not_found":
        s = f"Tôi không tìm thấy địa danh \"{r['query']}\". {r['message']}"
        return s + (f" Có phải bạn muốn hỏi: {'; '.join(r['suggestions'])}?" if r.get("suggestions") else " Bạn ghi rõ xã, huyện, tỉnh hoặc gửi toạ độ giúp tôi nhé?")
    if st == "bad_date":
        return f"{r['message']} Bạn cho tôi biết ngày cụ thể nhé?"
    if st == "use_top_risk":
        return "Khu vực này rất rộng. Bạn muốn xem những nơi nguy cơ cao nhất trong vùng vào ngày nào?"
    if st == "need_location":
        return "Bạn muốn hỏi khu vực nào? Hãy cho tôi biết xã, huyện, tỉnh hoặc chọn một ô trên bản đồ."
    return "Tôi chưa tra được dữ liệu cho câu hỏi này. Bạn hỏi lại kèm địa điểm và ngày cụ thể giúp tôi nhé?"


def one(tool: str, r: dict, rng=None, **kw) -> str:
    if r.get("status") == "no_events":
        return events(r, rng)
    if r.get("status") != "ok":
        return problem(r, rng)
    if "days" in r:
        return location(r, rng)
    return {"query_top_risk_areas": top, "lookup_historical_event": events}[tool](r, rng) if tool != "get_system_metrics" else metrics(r, rng, **kw)


def compare(rs: list[dict], rng=None) -> str:
    """So sánh nhiều địa điểm trong cùng một ngày."""
    ok = [r for r in rs if r.get("status") == "ok" and len(r["days"]) == 1]
    if len(ok) != len(rs) or len({r["days"][0]["date"] for r in ok}) != 1:
        return "\n\n".join(one("query_location_risk", r, rng) for r in rs)
    d0 = ok[0]["days"][0]["date"]
    key = lambda r: r["days"][0]["rank"]  # noqa: E731
    o = sorted(ok, key=key)
    lead = (f"{_loc(o[0]['location'])} có nguy cơ cao hơn." if key(o[0]) < key(o[1]) else "Hai nơi có nguy cơ ngang nhau.")
    body = "; ".join(f"{_loc(r['location'])} {pc(r['days'][0]['p_pct'])} (nguy cơ {r['days'][0]['risk']}, hạng {num(r['days'][0]['rank'])}/{num(r['total_cells'])})" for r in o)
    return f"Ngày {dm(d0)}: {body}. {lead} Đây là ô cao nhất trong mỗi khu vực. {_tail(ok[0], rng)}"


def compare_top(rs: list[dict], rng=None) -> str:
    """So sánh nhiều vùng cùng khoảng ngày: kết luận trước, danh sách từng vùng sau."""
    body = "\n\n".join(one("query_top_risk_areas", r, rng) for r in rs)
    if len({r.get("area") for r in rs}) != len(rs) or len({(r.get("from"), r.get("to")) for r in rs}) != 1 or any(r.get("status") != "ok" or not r.get("top_cells") for r in rs):
        return body
    v = lambda r: 0.05 if r["top_cells"][0]["p_pct"] == "<0.1" else float(r["top_cells"][0]["p_pct"])  # noqa: E731
    o = sorted(rs, key=v, reverse=True)
    nums = "; ".join(f"{r['area']} {pc(r['top_cells'][0]['p_pct'])}" for r in o)
    return (f"{o[0]['area']} có nguy cơ cao hơn, xét theo ô cao nhất mỗi vùng: {nums}." if v(o[0]) > v(o[1]) else f"Các vùng có nguy cơ ngang nhau, xét theo ô cao nhất mỗi vùng: {nums}.") + "\n\n" + body


def answer(calls: list[tuple[str, dict]], rng=None) -> str:
    if len(calls) > 1 and all(n == "query_top_risk_areas" for n, _ in calls):
        return compare_top([r for _, r in calls], rng)
    if len(calls) > 1 and all(n == "query_location_risk" for n, _ in calls):
        return compare([r for _, r in calls], rng)
    return "\n\n".join(one(n, r, rng) for n, r in calls)


# ───────────────────────── chế độ tool_router_only: câu cuối luôn dựng ở đây ─────────────────────────
# Các hàm ở trên giữ nguyên từng chữ: chúng là đáp án vàng của dữ liệu huấn luyện và câu thay thế của Giai đoạn 3.
_TIER = {"A": "ngày, vị trí và nguồn tin đều kiểm tra được", "B": "nguồn tin còn thiếu một phần (link hỏng, vị trí thô hoặc ngày ước lượng)",
         "C": "tin thu thập tự động, chưa ai duyệt", "GFA": "vụ suy ra từ ảnh vệ tinh"}
_FOCUS = (("viirs_cell", r"\b(viirs|diem nhiet|diem nong|o nhiet|cham (do|tren ban do))\b"), ("press_event", r"\b(bao chi|len bao|tren bao|vu chay (tren|len) bao)\b"),
          ("kiemlam_sim", r"\b(kiem lam|nesterov|mo phong)\b"), ("tiers", r"\b(nhom (a|b|c|gfa)|phan nhom|gfa)\b"),
          ("probability", r"\b(xac suat|phan tram|\d+ ?%|nguy co \d+)"), ("alert", r"\b(canh bao|nguong|bao dong)\b"))
NOT_UNDERSTOOD = ("Tôi chưa tra được dữ liệu cho câu này. Bạn thử hỏi lại kèm địa điểm (xã, huyện, tỉnh) và ngày muốn xem; "
                  "tôi cũng tra được các vụ cháy đã ghi nhận và số liệu đánh giá mô hình.")
ASK_PLACE = "Bạn muốn hỏi khu vực nào? Hãy cho tôi biết xã, huyện, tỉnh."
NO_MADE_UP = "Tôi không bịa, đoán hay sửa số liệu. Bạn cho tôi địa điểm cụ thể (xã, huyện, tỉnh) và ngày, tôi sẽ tra dự báo thật của VNFire."
OUT_OF_SCOPE = "Câu này nằm ngoài phạm vi của tôi. Tôi chỉ hỗ trợ tra nguy cơ cháy rừng, các vụ cháy đã ghi nhận và số liệu đánh giá mô hình VNFire."
HELLO = "Chào bạn, tôi là trợ lý VNFire. Tôi tra được nguy cơ cháy rừng theo địa điểm và ngày, những nơi nguy cơ cao nhất, các vụ cháy đã ghi nhận và độ chính xác của mô hình. Bạn muốn hỏi khu vực nào?"


def no_tool(llm_text: str, question: str) -> str:
    """LLM không gọi công cụ: chữ của nó chỉ được dùng để CHỌN một câu cố định, không bao giờ hiện ra."""
    t, q = words(llm_text), words(question)
    if re.search(r"\b(bia|che|doan|tu nghi|lam tron|sua (so|lai)|(cho|chon|noi|ghi|bao) dai)\b", q) and re.search(r"khong (bia|the tu|tu)|chi dua ra con so", t):
        return NO_MADE_UP
    if re.search(r"ngoai pham vi|chi (ho tro|tra loi)", t):
        return OUT_OF_SCOPE
    if re.search(r"\bchao\b", t):
        return HELLO
    return ASK_PLACE if re.search(r"khu vuc nao|o dau|dia diem|noi nao|xa huyen", t) and not re.search(r"khong (bia|the tu)", t) else NOT_UNDERSTOOD


def _d_tail(r: dict, low: bool = False) -> str:
    if r["kind"] == "hindcast":
        return "Đây là điểm mô hình tính lại cho ngày đã qua, không phải xác nhận có cháy."
    return f"Theo bản tin ngày {dm(r['as_of'])}; đây là xác suất, không phải khẳng định chắc chắn." + (" Xác suất thấp không có nghĩa là không thể cháy." if low else "")


def _d_location(r: dict) -> str:
    l, days, n = r["location"], r["days"], r["n_cells"]
    past, s = r["kind"] == "hindcast", []
    miss = r["note"] if r.get("note", "").startswith("Chưa có dữ liệu cho") and not past else ""
    if miss:  # khoảng ngày chỉ có một phần dữ liệu: nói trước khi đưa số
        s.append("Chỉ có dữ liệu cho " + (f"ngày {dm(days[0]['date'])}" if len(days) == 1 else f"{dm(days[0]['date'])} đến {dm(days[-1]['date'])}") + ". " + miss)
    if len(days) == 1:
        d = days[0]
        side = "vượt" if d["alert"] else "dưới"
        if n > 1:
            s.append(f"{_loc(l)}, ngày {dm(d['date'], past)}: nguy cơ {d['risk']}. Khu vực có {num(n)} ô rừng; ô cao nhất{f' (ở {h})' if (h := d.get('hottest')) and h != l['name'] else ''} có xác suất cháy rừng {pc(d['p_pct'])}, "
                     f"{side} ngưỡng cảnh báo {pc(d['threshold_pct'])}, xếp hạng {num(d['rank'])}/{num(r['total_cells'])} ô rừng cả nước (số càng nhỏ càng rủi ro).")
            a = d.get("alert_cells", 0)
            s.append(f"Số ô vượt ngưỡng cảnh báo: {num(a)} trong {num(n)} ô của khu vực." if a else f"Không ô nào trong {num(n)} ô của khu vực vượt ngưỡng cảnh báo.")
        else:
            s.append(f"{_loc(l)}, ngày {dm(d['date'], past)}: nguy cơ {d['risk']}, xác suất cháy rừng {pc(d['p_pct'])}, {side} ngưỡng cảnh báo {pc(d['threshold_pct'])}. "
                     f"Xếp hạng {num(d['rank'])}/{num(r['total_cells'])} ô rừng cả nước (số càng nhỏ càng rủi ro).")
    else:
        rows = [f"- {dm(d['date'])}: {pc(d['p_pct'])}, nguy cơ {d['risk']}, {'vượt' if d['alert'] else 'dưới'} ngưỡng {pc(d['threshold_pct'])}"
                + (f", {num(d['alert_cells'])}/{num(n)} ô vượt ngưỡng" if d.get("alert_cells") else "") for d in days]
        s.append(f"{_loc(l)}, từ {dm(days[0]['date'], past)} đến {dm(days[-1]['date'], past)}{f' (số của ô cao nhất trong {num(n)} ô rừng)' if n > 1 else ''}:\n" + "\n".join(rows) + "\n")
        k = sum(d["alert"] for d in days)
        s.append("Không ngày nào vượt ngưỡng cảnh báo." if not k else "Tất cả các ngày này đều vượt ngưỡng cảnh báo." if k == len(days)
                 else "Ngày vượt ngưỡng cảnh báo: " + ", ".join(dm(d["date"]) for d in days if d["alert"]) + ".")
    if w := r.get("weather_before"):
        s.append(f"Thời tiết ngày {dm(w['date'])}: chỉ số khô nóng FWI {num(w['fwi'])}, {num(w['dry_days'])} ngày liền không mưa, độ ẩm thấp nhất {pc(w['rh_min'])}.")
    if l.get("note") and l["level"] != "tỉnh":
        s.append(l["note"])
    s.append(_d_tail(r, not any(d["alert"] for d in days)))
    return "\n".join(x.strip() for x in s)  # mỗi ý một dòng, dễ đọc trong khung chat hẹp


def _d_top(r: dict) -> str:
    t = top(r)
    return t if r["from"] == r["to"] else t.replace("vượt ngưỡng cảnh báo.", "vượt ngưỡng cảnh báo trong những ngày này. Mỗi ô ghi ngày cao nhất của nó.", 1)


def _d_events(rs: list[dict]) -> str:
    """Nhiều lần tra trong một câu: vụ trùng chỉ kể một lần, nghĩa của các nhóm chỉ giải thích một lần."""
    out, seen, tiers = [], set(), []
    for r in rs:
        if r["status"] != "ok":
            out.append(one("lookup_historical_event", r))
            continue
        n, by = len(r["events"]), r["by_tier"]
        s = [f"Danh mục có {num(r['total'])} vụ khớp với \"{r['query']}\"" + (f" từ {dm(r['from'], True)} đến {dm(r['to'], True)}" if r.get("from") else "")
             + " (" + ", ".join(f"nhóm {t}: {num(k)} vụ" for t, k in by.items()) + ")." + (" Dưới đây là các vụ có nguồn đáng tin nhất:" if r["total"] > n else "")]
        dup = 0
        for e in r["events"]:
            if e["event_id"] in seen:
                dup += 1
                continue
            seen.add(e["event_id"])
            x = f"- {dm(e['date'], True)}: {e['place']}" + (f" ({e['province']})" if e.get("province") and fold(e["province"]) not in fold(e["place"]) else "")
            x += (f", khoảng {num(e['area_ha'])} ha" if e.get("area_ha") else "") + f"; nhóm {e['tier']}; {e['satellite']}."
            s.append(x + (f" {e['date_note'].rstrip('.')}." if e.get("date_note") else ""))
            if e["tier"] not in tiers:
                tiers.append(e["tier"])
        if dup:
            s.append(f"({num(dup)} vụ khác đã có trong danh sách trên.)")
        if r.get("satellite_note"):
            s.append(r["satellite_note"])
        out.append("\n".join(s))
    if tiers:
        out.append("Nhóm cho biết nguồn tin đầy đủ đến đâu, không phải mức độ nặng nhẹ. " + " ".join(f"Nhóm {t}: {_TIER[t]}." for t in tiers))
    return "\n\n".join(out)


def _d_metrics(r: dict, question: str) -> str:
    if r["topic"] != "definitions":
        return metrics(r)
    ks = [k for k, p in _FOCUS if re.search(p, words(question))] or (["probability"] if "%" in question else [])
    return " ".join(r[k] for k in ks) if ks else metrics(r)


def direct(calls: list[tuple[str, dict]], question: str = "") -> str:
    """Câu cuối của chế độ tool_router_only: chỉ từ JSON; `question` chỉ để chọn định nghĩa cần nêu."""
    ev = [r for n, r in calls if n == "lookup_historical_event" and r.get("status") in ("ok", "no_events")]
    if ev and len(ev) == len(calls):
        return _d_events(ev)
    if len(calls) > 1 and (all(n == "query_top_risk_areas" for n, _ in calls) or all(n == "query_location_risk" and r.get("status") == "ok" and len(r["days"]) == 1 for n, r in calls)
                           and len({r["days"][0]["date"] for _, r in calls}) == 1):
        return answer(calls)
    out = []
    for n, r in calls:
        ok = r.get("status") == "ok"
        out.append(_d_events([r]) if ok and n == "lookup_historical_event" else _d_location(r) if ok and "days" in r else _d_top(r) if ok and n == "query_top_risk_areas"
                   else _d_metrics(r, question) if ok and n == "get_system_metrics" else one(n, r))
    return "\n\n".join(out)
