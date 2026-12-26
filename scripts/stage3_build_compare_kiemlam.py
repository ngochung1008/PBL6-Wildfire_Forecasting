"""Giai đoạn 3 — So với Kiểm lâm (Nesterov mô phỏng) cho mô hình ĐANG PHỤC VỤ v5.0 + NWP ($0, không train, không dự báo lại).

Cùng cách tính với scripts/compare_kiemlam.py (bản đó chấm mô hình lõi fire_core), nhưng xác suất lấy từ cache dự báo
v5.0 + NWP mà eval_summary_canonical.json đã dùng, nên trang "So với Kiểm lâm" và "Đánh giá mô hình" ra cùng một số.

Đầu vào (chỉ đọc):
  data/v4/diag/test_lead1_nwp_..._release.parquet, data/v4/cube/feat/nesterov_log.npy, models/v4/meta.json
  reports/v6/stage2/eval_summary_canonical.json  — đối chiếu ba mức cấp III / IV / V và điểm vận hành Max F1
  reports/v4/compare_kiemlam.json                — đối chiếu phần Kiểm lâm (không phụ thuộc mô hình), kể cả theo tháng
Đầu ra:
  reports/v6/stage2/compare_kiemlam_nwp.json     — chỉ ghi khi MỌI phép đối chiếu đều khớp
Chạy:  PYTHONPATH=. python -X utf8 scripts/stage3_build_compare_kiemlam.py      (vài giây)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_local_d012 as S  # noqa: E402
from vnfire.features.fwi import nesterov_class  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402

OUT = S.OUT / "compare_kiemlam_nwp.json"
LEVELS = ((3, "≥ cấp III", ">=III"), (4, "≥ cấp IV", ">=IV"), (5, "cấp V", "V"))  # mức, tên hiển thị, khoá JSON chuẩn


def read(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def check(name: str, got: float, want: float, tol: float) -> None:
    if not abs(got - want) <= tol + 1e-12:
        raise SystemExit(f"KHÔNG KHỚP {name}: tính được {got}, nguồn đối chiếu {want} (dung sai {tol}). Không ghi file.")


def main() -> None:
    canon, old, meta = read("reports/v6/stage2/eval_summary_canonical.json"), read("reports/v4/compare_kiemlam.json"), read("models/v4/meta.json")
    days, d = S.load_test()
    Y, P = d["y"], d["v50"].astype(np.float32)  # float32 như lúc phục vụ (vnfire/ops/daily.py)
    n_days, n_fire = len(days), int(Y.sum())
    rank = S.day_rank(d["v50"])
    forest = load_grid()["is_forest_eligible"].to_numpy(dtype=bool)
    nest = np.load(S.FEAT / "nesterov_log.npy", mmap_mode="r")
    cls = nesterov_class(np.expm1(np.asarray(nest[days - 1], dtype=np.float64)))  # tính tại ngày as-of = ngày đích − 1
    thr = np.float32(meta["thresholds"]["fire_nwp"]["1"])

    def score(alert: np.ndarray) -> dict:
        m, n = S.prf(Y, alert), int(alert.sum())
        return {"o_canh_bao_moi_ngay": round(n / n_days, 1), "ty_le_dien_tich": round(n / Y.size, 4),
                "bat_duoc": int((alert & Y).sum()), "recall": round(m["R"], 6), "precision": round(m["P"], 6), "f1": round(m["F1"], 6)}

    rows, alert = {}, P >= thr
    for lvl, name, key in LEVELS:
        kl = forest[None, :] & (cls >= lvl)
        a, b = score(kl), score(rank <= kl.sum(axis=1)[:, None])
        need = int(np.ceil(np.quantile(rank[Y], S.prf(Y, kl)["R"])))
        rows[name] = {"kiem_lam_nesterov": a, "v4_cung_dien_tich": b, "v4_bat_them": f"{b['bat_duoc'] / a['bat_duoc']:.2f}×",
                      "v4_bat_bang_chi_can_o_moi_ngay": need,
                      "v4_bat_bang_dien_tich_bang": round(need / a["o_canh_bao_moi_ngay"], 3)}
        # JSON chuẩn: tỉ lệ làm tròn 6 chữ số, số ô/ngày làm tròn tới ô (750,2 → 750); số ô cần là số nguyên, phải trùng
        c = next(r for r in canon["kiemlam"]["test"] if r["level"] == key)
        for what, got, want, tol in (("KL ô/ngày", a["o_canh_bao_moi_ngay"], c["kl_cells_day"], 0.55), ("KL recall", a["recall"], c["kl_R"], 1e-6),
                                     ("KL precision", a["precision"], c["kl_P"], 1e-6), ("recall", b["recall"], c["v50_R"], 1e-6),
                                     ("precision", b["precision"], c["v50_P"], 1e-6), ("số ô cần", need, c["v50_need"], 0)):
            check(f"{name} · {what} (JSON chuẩn)", got, want, tol)
        # bản so sánh cũ của mô hình lõi: phần Kiểm lâm phải y nguyên (tỉ lệ ở đó làm tròn 3 chữ số)
        o = old["rows"][name]["kiem_lam_nesterov"]
        for k, tol in (("o_canh_bao_moi_ngay", 0), ("ty_le_dien_tich", 0), ("bat_duoc", 0), ("recall", 5e-4), ("precision", 5e-4), ("f1", 5e-4)):
            check(f"{name} · KL {k} (bản cũ)", a[k], o[k], tol)

    f1, h = score(alert), canon["headline"]["test"]
    for k, want, tol in (("recall", h["op_F1"]["R"], 1e-6), ("precision", h["op_F1"]["P"], 1e-6), ("f1", h["op_F1"]["F1"], 1e-6),
                         ("o_canh_bao_moi_ngay", h["op_F1"]["cells_day"], 0.05)):
        check(f"ngưỡng Max F1 · {k} (JSON chuẩn)", f1[k], want, tol)
    check("số ngày", n_days, h["n_days"], 0)
    check("số ô-ngày cháy", n_fire, h["n_pos"], 0)

    month = (S.DATE0 + pd.to_timedelta(days, unit="D")).month.to_numpy()
    by_month = {}
    for lvl in (3, 4):
        kl, tab = forest[None, :] & (cls >= lvl), {}
        for m in range(1, 13):
            i = month == m
            nd, n_kl, n_al = int(i.sum()), int(kl[i].sum()), int(alert[i].sum())
            tab[str(m)] = {"kl_o_canh_bao_ngay": round(n_kl / nd, 1), "kl_precision": round(int((kl[i] & Y[i]).sum()) / max(n_kl, 1), 3),
                           "o_chay_ngay": round(int(Y[i].sum()) / nd, 1), "v4_o_canh_bao_ngay": round(n_al / nd, 1),
                           "v4_precision": round(int((alert[i] & Y[i]).sum()) / max(n_al, 1), 3)}
            for k in ("kl_o_canh_bao_ngay", "kl_precision", "o_chay_ngay"):
                check(f"tháng {m} · cấp ≥ {lvl} · {k} (bản cũ)", tab[str(m)][k], old[f"theo_thang_cap{lvl}"][str(m)][k], 0)
        by_month[f"theo_thang_cap{lvl}"] = tab

    rel = canon["model"]["release"]
    out = {
        "model": f"{rel} + NWP", "model_component": "fire_nwp", "model_trained_at_vn": canon["model"]["trained_at_vn"],
        "generated_by": "scripts/stage3_build_compare_kiemlam.py",
        "sources": ["data/v4/diag/test_lead1_nwp_2025-01-01_2026-12-10_release.parquet", "data/v4/cube/feat/nesterov_log.npy"],
        "checked_against": ["reports/v6/stage2/eval_summary_canonical.json", "reports/v4/compare_kiemlam.json (chỉ phần Kiểm lâm)"],
        "notes": {"khoa_v4": "Khoá 'v4_*' là tên cũ giữ để cùng cấu trúc với reports/v4/compare_kiemlam.json; số là của mô hình ghi ở 'model'.",
                  "kiemlam": canon["notes"]["kiemlam_sim"], "nwp": canon["model"]["nwp_in_eval"]},
        "test": [str((S.DATE0 + pd.Timedelta(days=int(t))).date()) for t in (days[0], days[-1])],
        "lead": 1, "o_ngay_chay": n_fire, "so_ngay": n_days, "rows": rows,
        "v4_nguong_F1": {"threshold": round(float(thr), 6), **f1}, **by_month}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"→ {OUT.relative_to(ROOT)}: mọi phép đối chiếu khớp")
    print(json.dumps(rows["≥ cấp III"], ensure_ascii=False))


if __name__ == "__main__":
    main()
