"""Đồng bộ bản tin dự báo hằng ngày từ Modal Volume về máy local (chạy tự động bằng Windows Task Scheduler).

Thứ tự mỗi lần chạy:
1. Kiểm tra định mức Modal (``modal billing summary --json``) cho tháng hiện tại.
   - Đã bị tính tiền thật (``billed_cost`` > ``--max-billed``)  -> KHÔNG tải, ghi cảnh báo, thoát mã 2.
   - Credit còn lại ước tính < ``--min-credit``                 -> vẫn tải nhưng ghi cảnh báo.
2. Liệt kê ``data/v4/predictions`` trên Volume, tải các ngày as-of còn thiếu ở local (mặc định 30 ngày gần nhất),
   luôn tải lại ``latest.json`` và ``verification.csv``.
3. Ghi ``data/v4/predictions/sync_status.json`` (API ``/api/v4/status`` trả về trường này).

Đọc Volume bằng SDK từ máy local: không khởi tạo container, nên không tốn chi phí tính toán
(chỉ băng thông tải về, vài MB mỗi ngày, nằm trong hạn mức egress miễn phí).

Chạy tay:  python -X utf8 -m vnfire.ops.sync_local
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from vnfire.config import V4_PRED, now_vn

VOLUME = os.environ.get("VNFIRE_MODAL_VOLUME", "vnfire-v4")
REMOTE = "data/v4/predictions"
FILES_PER_DAY = ("cells.parquet", "pixels.parquet", "summary.json")
OPTIONAL_PER_DAY = ("cells_005.parquet",)  # from the 0.05° release on; older days do not have it
LOG = V4_PRED.parent / "logs" / "sync_local.log"
STATUS = V4_PRED / "sync_status.json"


def _log(msg: str) -> None:
    line = f"[{now_vn():%Y-%m-%d %H:%M:%S} VN] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _modal_cli() -> list[str]:
    exe = shutil.which("modal")
    return [exe] if exe else [sys.executable, "-m", "modal"]


def check_quota(monthly_credit: float, timeout: int = 120) -> dict:
    """Billing summary of the current month. Credit còn lại = credit tháng của gói - credit đã dùng (ước tính)."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    out = subprocess.run(_modal_cli() + ["billing", "summary", "--json"], capture_output=True, text=True,
                         timeout=timeout, env=env, encoding="utf-8")
    if out.returncode != 0:
        raise RuntimeError(f"modal billing summary failed: {out.stderr.strip()[-300:]}")
    d = json.loads(out.stdout)
    adj, br = d.get("adjustments", {}), d.get("metered_cost_breakdown", {})
    used = -float(adj.get("credits", 0) or 0)
    return {
        "month_metered_usd": round(float(d.get("metered_cost", 0) or 0), 2),
        "month_billed_usd": round(float(d.get("billed_cost", 0) or 0), 2),
        "credits_used_usd": round(used, 2),
        "monthly_credit_usd": monthly_credit,
        "credits_left_usd_est": round(monthly_credit - used, 2),
        "deployed_apps_usd": round(float(br.get("deployed_apps", 0) or 0), 2),
        "ephemeral_apps_usd": round(float(br.get("ephemeral_apps", 0) or 0), 2),
    }


def _download(vol, remote: str, local: Path, retries: int = 3) -> int:
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            n = 0
            with tmp.open("wb") as f:
                for chunk in vol.read_file(remote):
                    f.write(chunk)
                    n += len(chunk)
            tmp.replace(local)  # atomic: the API never sees a half-written file
            return n
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise
            _log(f"retry {attempt} {remote}: {exc}")
            time.sleep(10 * attempt)
    return 0


def sync(days: int = 30) -> dict:
    import modal

    vol = modal.Volume.from_name(VOLUME)
    remote_days = sorted(
        Path(e.path).name for e in vol.listdir(REMOTE) if e.type == modal.volume.FileEntryType.DIRECTORY
    )[-days:]
    fetched: list[str] = []
    for day in remote_days:
        remote = {Path(e.path).name: e for e in vol.listdir(f"{REMOTE}/{day}")}
        want = [n for n in FILES_PER_DAY + OPTIONAL_PER_DAY if n in remote]

        def stale(name: str) -> bool:  # missing, or re-issued on Modal since the last download (size or newer mtime)
            f = V4_PRED / day / name
            return not f.is_file() or f.stat().st_size != remote[name].size or f.stat().st_mtime < remote[name].mtime

        want = [n for n in want if stale(n)]
        if not want:
            continue
        for name in want:
            try:
                _download(vol, f"{REMOTE}/{day}/{name}", V4_PRED / day / name)
            except Exception as exc:  # noqa: BLE001
                _log(f"skip {day}/{name}: {exc}")
        fetched.append(day)
    top = {Path(e.path).name for e in vol.listdir(REMOTE)}
    for name in ("hotspots_recent.parquet", "hotspots_recent.json"):  # lớp điểm đang cháy (có từ 21/12/2026)
        if name in top:
            _download(vol, f"{REMOTE}/{name}", V4_PRED / name)
    for name in ("verification.csv", "latest.json"):  # latest.json last: it points at a day already on disk
        _download(vol, f"{REMOTE}/{name}", V4_PRED / name)
    latest = json.loads((V4_PRED / "latest.json").read_text(encoding="utf-8"))
    return {"remote_days": len(remote_days), "fetched_days": fetched, "latest_as_of": latest.get("as_of"),
            "latest_issued_at_vn": latest.get("issued_at_vn")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=30, help="số ngày as-of gần nhất cần có ở local")
    ap.add_argument("--monthly-credit", type=float, default=float(os.environ.get("VNFIRE_MODAL_MONTHLY_CREDIT", 30)),
                    help="credit miễn phí mỗi tháng của gói Modal (Starter: 30 USD)")
    ap.add_argument("--min-credit", type=float, default=2.0, help="cảnh báo khi credit còn lại thấp hơn (USD)")
    ap.add_argument("--max-billed", type=float, default=0.0, help="dừng tải nếu tháng này đã bị tính tiền quá mức (USD)")
    ap.add_argument("--skip-quota", action="store_true", help="bỏ qua bước kiểm tra định mức")
    a = ap.parse_args(argv)

    status: dict = {"checked_at_vn": now_vn().isoformat(timespec="minutes"), "ok": False, "warnings": []}
    code = 0
    try:
        if not a.skip_quota:
            q = check_quota(a.monthly_credit)
            status["quota"] = q
            _log(f"quota: metered {q['month_metered_usd']}$ · billed {q['month_billed_usd']}$ · "
                 f"credit còn ~{q['credits_left_usd_est']}$/{a.monthly_credit}$")
            if q["month_billed_usd"] > a.max_billed:
                msg = f"Modal đã tính tiền {q['month_billed_usd']}$ trong tháng (> {a.max_billed}$): không tải"
                status["warnings"].append(msg)
                _log("STOP " + msg)
                code = 2
            elif q["credits_left_usd_est"] < a.min_credit:
                msg = f"Credit Modal còn ~{q['credits_left_usd_est']}$ (< {a.min_credit}$): cân nhắc tạm dừng app vnfire-v4-daily"
                status["warnings"].append(msg)
                _log("WARN " + msg)
        if code == 0:
            res = sync(a.days)
            status.update(res, ok=True)
            _log(f"sync OK: as-of {res['latest_as_of']} (phát {res['latest_issued_at_vn']}), tải mới {res['fetched_days']}")
            today = now_vn().date().isoformat()
            if res["latest_as_of"] and res["latest_as_of"] < today and now_vn().hour >= 19:
                msg = f"Bản tin mới nhất là {res['latest_as_of']}, chưa có bản hôm nay {today}: kiểm tra app vnfire-v4-daily"
                status["warnings"].append(msg)
                _log("WARN " + msg)
    except Exception as exc:  # noqa: BLE001
        status["error"] = str(exc)[-500:]
        _log(f"ERROR {exc}")
        code = 1
    if status["warnings"] or status.get("error"):
        from vnfire.ops.notify import notify

        notify(" | ".join(status["warnings"] + ([f"Đồng bộ lỗi: {status['error']}"] if status.get("error") else [])),
               "ERROR" if code else "WARN")
    V4_PRED.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
