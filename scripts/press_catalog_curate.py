"""Áp dụng sửa tay (curation_v6.json + seed mới + review_log.csv) lên danh mục tin báo HIỆN CÓ, không chạy lại Google News.

Dùng khi chỉ cần thêm vài vụ nhập tay / gộp trùng / loại tin không phải vụ cháy mà KHÔNG muốn tạo lại 108 vụ Google News
(nhóm C) bằng bộ trích mới (mã GN_ và ngày có thể đổi, làm lệch những gì đã kiểm tra). Mọi thay đổi đều có lý do trong
data/v4/raw/press_news/curation_v6.json.

Việc làm:
  1. sao lưu press_events_v6.parquet → press_events_v6.before_curation_<ngày>.parquet (không ghi đè bản sao lưu cũ)
  2. dựng lại CHỈ các seed trong "added_after_eval_freeze" từ manual_seed_events.csv (định vị, kiểm tra link, vệ tinh)
  3. bổ sung cột ngày mới cho dòng cũ, KHÔNG sửa giá trị cũ: date_ref = fire_date; tin Google News cũ được ghi
     fire_date_source = "pub_date_legacy" (ngày cháy cũ CHÍNH LÀ ngày đăng báo)
  4. gộp trùng / loại / thêm cờ / đánh dấu curated_after_freeze; áp nhật ký duyệt tay
  5. ghi parquet + csv

Không đụng mô hình, trọng số hay reports/v6/stage3/eval_summary_canonical.json (bộ 16 vụ đánh giá dựng từ
reports/v6/stage2/press_ranks_d2.csv, cố định).

Chạy:  PYTHONIOENCODING=utf-8 python -X utf8 scripts/press_catalog_curate.py [--offline] [--dry-run]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import press_events_extract as X  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402


def _join(*parts) -> str:
    out = []
    for p in parts:
        out += [x for x in str(p or "").split(";") if x and x not in ("None", "nan")]
    return ";".join(dict.fromkeys(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="không kiểm tra link mới (dùng cache)")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in thay đổi, không ghi file")
    args = ap.parse_args()
    cur = X.load_curation()
    new_ids = cur.get("added_after_eval_freeze", [])
    df = pd.read_parquet(X.OUT)
    n0 = len(df)

    # 2) seed mới
    geo = X.Geocoder()
    seeds = [e for e in X.seed_events(geo) if e["event_id"] in new_ids]
    missing = set(new_ids) - {e["event_id"] for e in seeds}
    if missing:
        raise SystemExit(f"không thấy seed {sorted(missing)} trong manual_seed_events.csv")
    for e in seeds:
        e["dup_of_event_id"] = None
    X.check_urls(seeds, recheck=False, offline=args.offline)
    X.sat_match(seeds)
    new = X.finalize(seeds, load_grid())

    # 3) cột mới cho dòng cũ (không sửa giá trị cũ)
    old = df[~df["event_id"].isin(new_ids)].copy()
    for c in new.columns:
        if c not in old:
            old[c] = None
    old["date_ref"] = old["date_ref"].fillna(old["fire_date"])
    legacy = old["origin"].str.startswith("gnews") & (old["date_method"] == "pub_date")
    old["fire_date_source"] = old["fire_date_source"].fillna(old["date_method"].where(~legacy, "pub_date_legacy"))
    old["published_at"] = old["published_at"].fillna(old["pub_date"])
    old.loc[old["kind"] == "press", "article_type"] = old.loc[old["kind"] == "press", "article_type"].fillna("report")
    old["curated_after_freeze"] = False
    out = pd.concat([old, new[old.columns]], ignore_index=True)

    # 4) sửa tay
    ix = {e: i for i, e in enumerate(out["event_id"])}
    log = []
    for eid, canon in cur.get("duplicates", {}).items():
        if eid not in ix or canon not in ix:
            raise SystemExit(f"duplicates: không thấy {eid} hoặc {canon}")
        i, k = ix[eid], ix[canon]
        out.at[i, "dup_of_event_id"] = canon
        out.at[k, "merged_ids"] = _join(out.at[k, "merged_ids"], eid, out.at[i, "merged_ids"])
        log.append(f"trùng   {eid} → {canon}")
    for eid, why in cur.get("exclude", {}).items():
        if eid not in ix:
            raise SystemExit(f"exclude: không thấy {eid}")
        out.at[ix[eid], "excluded_reason"] = why
        log.append(f"loại    {eid}: {why}")
    for eid, fl in cur.get("flags", {}).items():
        if eid not in ix:
            raise SystemExit(f"flags: không thấy {eid}")
        out.at[ix[eid], "flags"] = _join(out.at[ix[eid], "flags"], *fl)
        log.append(f"cờ      {eid}: +{','.join(fl)}")
    for eid in new_ids:
        out.at[ix[eid], "curated_after_freeze"] = True
        log.append(f"thêm    {eid} (curated_after_freeze)")
    out = X.apply_review(out)
    out["curated_after_freeze"] = out["curated_after_freeze"].astype(bool)
    out = out.sort_values(["date_ref", "event_id"]).reset_index(drop=True)

    keep = out["dup_of_event_id"].isna() & out["excluded_reason"].isna()
    print("\n".join("  " + x for x in log))
    for r in new.itertuples():
        print(f"  seed {r.event_id}: {r.fire_date} {r.province} / {r.district} / {r.commune} · {r.geo_level} ±{r.geo_err_km} km"
              f" · HTTP {r.http_status} · cờ [{r.flags}] · grid {r.grid_id_010} (rừng: {r.in_forest_grid})")
    print(f"  dòng: {n0} → {len(out)} · hiển thị sau khử trùng/loại: {int(keep.sum())}"
          f" (tin báo {int((keep & (out['kind'] == 'press')).sum())}, GFA {int((keep & (out['kind'] != 'press')).sum())})")
    if args.dry_run:
        print("  --dry-run: không ghi file")
        return
    bak = X.OUT.with_name(f"press_events_v6.before_curation_{date.today():%Y%m%d}.parquet")
    if not bak.exists():
        shutil.copy2(X.OUT, bak)
        print(f"  sao lưu → {bak.relative_to(ROOT)}")
    out.to_parquet(X.OUT, index=False)
    out.to_csv(X.OUT.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"→ {X.OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
