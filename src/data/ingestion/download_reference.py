"""Tải các file tham chiếu: Hansen (che phủ cây, mất rừng), GADM (ranh giới tỉnh), ONI (El Niño).

    python -m src.data_ingestion.download_reference              # cả ba
    python -m src.data_ingestion.download_reference --only gadm  # chỉ GADM, vài trăm KB

File đang tải ghi vào .part, xong mới đổi tên, nên chạy lại không bị nhận nhầm file dở.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
RAW = ROOT / "data" / "raw"
HANSEN_BASE = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12"
GROUPS = {
    "gadm": [(RAW / "admin" / "gadm41_VNM_1.json.zip", "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_VNM_1.json.zip")],
    "oni": [(RAW / "climate" / "oni.data", "https://psl.noaa.gov/data/correlation/oni.data")],
    "hansen": [
        (RAW / "hansen" / f"Hansen_GFC-2024-v1.12_{layer}_{lat}_100E.tif", f"{HANSEN_BASE}/Hansen_GFC-2024-v1.12_{layer}_{lat}_100E.tif")
        for lat in ("10N", "20N", "30N")
        for layer in ("treecover2000", "lossyear")
    ],
}


def fetch(target: Path, url: str) -> None:
    if target.exists():
        print(f"Đã có {target.name}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    part.replace(target)
    print(f"Đã tải {target.name}: {target.stat().st_size / 2**20:.1f} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=sorted(GROUPS), nargs="*", default=sorted(GROUPS))
    args = parser.parse_args()
    for group in args.only:
        for target, url in GROUPS[group]:
            fetch(target, url)


if __name__ == "__main__":
    main()
