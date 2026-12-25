"""scripts/v5_experiments_report.py
Tổng hợp reports/v5/exp/*.json (thí nghiệm v5, chạy bằng modal_apps/train_v5.py::experiments) thành
reports/v5/EXPERIMENTS.md và reports/v5/experiments_summary.json.

Quy tắc chọn (chỉ dùng số val 2024; test chỉ để báo cáo). Mục tiêu v5 là bắt thêm cháy ở miền Bắc mà KHÔNG làm
cảnh báo kém tin cậy hơn, nên xét mọi cặp (mô hình, cách phát cảnh báo):
  - loại nếu precision val < 98% precision val của E0 (v4.2 tái lập, ngưỡng toàn quốc);
  - loại nếu F1 val thấp hơn F1 val của E0 quá 0,002;
  - loại mô hình trộn (stacking) nếu PR-AUC val không hơn thành phần chính quá 0,002 (phải phục vụ 2 mô hình mà không đáng);
  - trong số còn lại, chọn recall val trung bình của Đông Bắc và Bắc Trung Bộ cao nhất.
Quy tắc này được đặt SAU khi xem kết quả thí nghiệm (số test được in cùng lúc), nhưng chỉ áp trên số val.

Chạy:  PYTHONPATH=. python -X utf8 scripts/v5_experiments_report.py [--dir reports/v5/exp]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NORTH = ("Tây Bắc", "Đông Bắc", "ĐB sông Hồng", "Bắc Trung Bộ")
DESC = {
    "E0_base": "v4.2 tái lập (153→143 đặc trưng v4, nhãn gốc)",
    "E1_regw": "v4 + trọng số mẫu dương theo vùng (alpha 0,5)",
    "E2_regfeat": "v4 + 10 đặc trưng hoạt động cháy cấp vùng",
    "E3_cond": "mô hình 'điều kiện': bỏ toàn bộ lịch sử cháy",
    "E4_extlabel": "v5 + nhãn mở rộng (mọi vệ tinh VIIRS, rừng + cây bụi); chấm trên nhãn gốc",
    "E5_v5_regw": "v5 + trọng số vùng",
}
POL = {"national": "ngưỡng toàn quốc", "regional": "ngưỡng theo vùng", "quota": "chia diện tích theo vùng"}


def f(x, d=3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def pc(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def main(exp_dir: Path) -> dict:
    res = {}
    for p in sorted(exp_dir.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        res[r["name"]] = r
    if not res:
        raise SystemExit(f"không có kết quả trong {exp_dir}")

    # ---- chọn (mô hình, cách phát cảnh báo) theo val
    e0 = res["E0_base"]["val"]["national"]
    north = lambda x: (x["recall_by_region"].get("Đông Bắc", 0) + x["recall_by_region"].get("Bắc Trung Bộ", 0)) / 2  # noqa: E731
    pairs = []
    for n, r in res.items():
        if n.startswith("S_"):
            comp = n[2:].split("+")[0]
            if comp in res and r["val"]["ranking"]["pr_auc"] - res[comp]["val"]["ranking"]["pr_auc"] <= 0.002:
                continue
        for k in POL:
            x = r["val"].get(k)
            if x and x["precision"] >= 0.98 * e0["precision"] and x["f1"] >= e0["f1"] - 0.002:
                pairs.append((north(x), n, k))
    _, best, policy = max(pairs)
    vb = res[best]["val"]
    p_nat = e0["precision"]

    L = ["# Thí nghiệm v5 — kết quả", "",
         f"Tầm dự báo chấm điểm: {next(iter(res.values())).get('eval_lead', 1)} ngày. "
         f"Val = 2024 (dùng để CHỌN). Test = {next(iter(res.values())).get('test_period', ['2025-01-01', '?'])[0]} → "
         f"{next(iter(res.values())).get('test_period', ['', '?'])[1]} (chỉ BÁO CÁO, không dùng để chọn).",
         "Mỗi thí nghiệm huấn luyện tầm 1–3 ngày, cùng cấu hình LightGBM 'regularised', hiệu chỉnh isotonic trên 2024.", "",
         "## 1. Xếp hạng (không phụ thuộc ngưỡng)", "",
         "| Thí nghiệm | Mô tả | Val PR-AUC | Val PR-AUC cháy mới | Test PR-AUC | Test PR-AUC cháy mới | Test bắt top 5% | Test top 5% cháy mới | % gain lịch sử cháy |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, r in sorted(res.items()):
        v, t = r["val"]["ranking"], r["test"]["ranking"]
        L.append(f"| {'**' + n + '**' if n == best else n} | {DESC.get(n, 'trộn logit (stacking) ' + n)} | {f(v['pr_auc'], 4)} | "
                 f"{f(v.get('pr_auc_new_only'), 4)} | {f(t['pr_auc'], 4)} | {f(t.get('pr_auc_new_only'), 4)} | "
                 f"{pc(t.get('recall_top5'))} | {pc(t.get('recall_top5_new'))} | {pc(r.get('fire_history_share'))} |")
    L += ["", "## 2. Phát cảnh báo (cùng mô hình, 3 cách đặt ngưỡng)", "",
          "| Thí nghiệm | Cách | Tập | Cảnh báo/ngày | Precision | Recall | F1 | Recall cháy mới | Recall Đông Bắc | Recall Bắc Trung Bộ |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in sorted(res.items()):
        for k in POL:
            for s in ("val", "test"):
                x = r[s].get(k)
                if not x:
                    continue
                rb = x.get("recall_by_region", {})
                L.append(f"| {n} | {POL[k]} | {s} | {f(x['alerts_per_day'], 1)} | {f(x['precision'])} | {f(x['recall'])} | "
                         f"{f(x['f1'])} | {f(x.get('recall_new'))} | {f(rb.get('Đông Bắc'))} | {f(rb.get('Bắc Trung Bộ'))} |")
    L += ["", "## 3. Theo vùng — PR-AUC test của mô hình được chọn so với E0 (v4.2 tái lập)", "",
          "| Vùng | E0_base | " + best + " |", "|---|---|---|"]
    if "E0_base" in res:
        for reg, v0 in res["E0_base"]["test"]["ranking"].get("pr_auc_by_region", {}).items():
            v1 = res[best]["test"]["ranking"].get("pr_auc_by_region", {}).get(reg)
            L.append(f"| {reg} | {f(v0, 4)} | {f(v1, 4)} |")
    t_sel = res[best]["test"][policy]
    t0 = res.get("E0_base", {}).get("test", {}).get("national")
    L += ["", "## 4. Lựa chọn (theo val 2024)", "",
          f"- Mô hình: **{best}** — {DESC.get(best, '')} (val PR-AUC {f(res[best]['val']['ranking']['pr_auc'], 4)}).",
          f"- Cách phát cảnh báo: **{POL[policy]}** (val F1 {f(vb[policy]['f1'])}, precision {f(vb[policy]['precision'])}; "
          f"E0 val F1 {f(e0['f1'])}, precision {f(p_nat)}; recall val Đông Bắc {f(vb[policy]['recall_by_region'].get('Đông Bắc'))}"
          f" so với E0 {f(e0['recall_by_region'].get('Đông Bắc'))}, Bắc Trung Bộ {f(vb[policy]['recall_by_region'].get('Bắc Trung Bộ'))}"
          f" so với E0 {f(e0['recall_by_region'].get('Bắc Trung Bộ'))}).",
          f"- Các cặp đạt điều kiện: {', '.join(f'{n}/{k} (miền Bắc {f(v)})' for v, n, k in sorted(pairs, reverse=True))}.",
          "", "Quy tắc chọn " + __doc__.split("Quy tắc chọn")[1].split("Chạy:")[0].strip().split("\n")[0],
          *[ln.strip() if ln.strip().startswith("-") else ln.strip() for ln in
            __doc__.split("Quy tắc chọn")[1].split("Chạy:")[0].strip().split("\n")[1:]],
          "", "Trên test (chỉ báo cáo):",
          f"- {best} · {POL[policy]}: {f(t_sel['alerts_per_day'], 1)} cảnh báo/ngày, precision {f(t_sel['precision'])}, "
          f"recall {f(t_sel['recall'])}, recall cháy mới {f(t_sel.get('recall_new'))}, "
          f"Đông Bắc {f(t_sel.get('recall_by_region', {}).get('Đông Bắc'))}, Bắc Trung Bộ {f(t_sel.get('recall_by_region', {}).get('Bắc Trung Bộ'))}."]
    if t0:
        L.append(f"- E0 (v4.2 tái lập) · toàn quốc: {f(t0['alerts_per_day'], 1)} cảnh báo/ngày, precision {f(t0['precision'])}, "
                 f"recall {f(t0['recall'])}, recall cháy mới {f(t0.get('recall_new'))}, "
                 f"Đông Bắc {f(t0.get('recall_by_region', {}).get('Đông Bắc'))}, Bắc Trung Bộ {f(t0.get('recall_by_region', {}).get('Bắc Trung Bộ'))}.")
    L += ["", "Ghi chú: thí nghiệm dùng mô hình không có dự báo thời tiết (fire_core). Bản phát hành huấn luyện đủ tầm 1–90 ngày,",
          "thêm fire_nwp, rồi kiểm tra tiêu chí chấp nhận (PR-AUC tầm 1 có NWP ≥ 0,207; bắt ≥ 80,6% ở cùng diện tích Kiểm lâm ≥ III;",
          "precision ≥ 0,249; recall miền Bắc / cháy mới / vụ báo chí tốt hơn v4.2)."]
    out = ROOT / "reports" / "v5"
    (out / "EXPERIMENTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summ = {"chosen_model": best, "chosen_policy": policy, "selection_rule": __doc__.split("Quy tắc chọn")[1].split("Chạy:")[0].strip(),
            "val": {k: res[best]["val"].get(k) for k in ("ranking", policy)}, "test": {k: res[best]["test"].get(k) for k in ("ranking", policy)}}
    (out / "experiments_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"chọn {best} · {policy} -> {out / 'EXPERIMENTS.md'}")
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "reports" / "v5" / "exp"))
    main(Path(ap.parse_args().dir))
