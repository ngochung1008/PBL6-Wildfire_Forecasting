"""Province units after the 1 July 2025 reorganisation (Nghị quyết 202/2025/QH15): 63 -> 34.

The 2025 provincial merger joined whole provinces (no old province was split), so the new unit of every
0.10° cell follows from its pre-merger GADM province by a lookup. Historical statistics keep the old names
(`province_old`); everything shown to users uses the current unit (`province`).
"""

from __future__ import annotations

# new unit -> old GADM 4.1 names merged into it (GADM spelling, as in data/v4/static/cell_province.parquet)
NEW_TO_OLD: dict[str, tuple[str, ...]] = {
    # 11 units unchanged
    "Hà Nội": ("Hà Nội",),
    "Huế": ("Thừa Thiên Huế",),
    "Lai Châu": ("Lai Châu",),
    "Điện Biên": ("Điện Biên",),
    "Sơn La": ("Sơn La",),
    "Lạng Sơn": ("Lạng Sơn",),
    "Quảng Ninh": ("Quảng Ninh",),
    "Thanh Hóa": ("Thanh Hóa",),
    "Nghệ An": ("Nghệ An",),
    "Hà Tĩnh": ("Hà Tĩnh",),
    "Cao Bằng": ("Cao Bằng",),
    # 23 merged units
    "Tuyên Quang": ("Tuyên Quang", "Hà Giang"),
    "Lào Cai": ("Lào Cai", "Yên Bái"),
    "Thái Nguyên": ("Thái Nguyên", "Bắc Kạn"),
    "Phú Thọ": ("Phú Thọ", "Vĩnh Phúc", "Hoà Bình"),
    "Bắc Ninh": ("Bắc Ninh", "Bắc Giang"),
    "Hưng Yên": ("Hưng Yên", "Thái Bình"),
    "Hải Phòng": ("Hải Phòng", "Hải Dương"),
    "Ninh Bình": ("Ninh Bình", "Hà Nam", "Nam Định"),
    "Quảng Trị": ("Quảng Trị", "Quảng Bình"),
    "Đà Nẵng": ("Đà Nẵng", "Quảng Nam"),
    "Quảng Ngãi": ("Quảng Ngãi", "Kon Tum"),
    "Gia Lai": ("Gia Lai", "Bình Định"),
    "Khánh Hòa": ("Khánh Hòa", "Ninh Thuận"),
    "Lâm Đồng": ("Lâm Đồng", "Đắk Nông", "Bình Thuận"),
    "Đắk Lắk": ("Đắk Lắk", "Phú Yên"),
    "Hồ Chí Minh": ("Hồ Chí Minh", "Bình Dương", "Bà Rịa-Vũng Tàu"),
    "Đồng Nai": ("Đồng Nai", "Bình Phước"),
    "Tây Ninh": ("Tây Ninh", "Long An"),
    "Cần Thơ": ("Cần Thơ", "Sóc Trăng", "Hậu Giang"),
    "Vĩnh Long": ("Vĩnh Long", "Bến Tre", "Trà Vinh"),
    "Đồng Tháp": ("Đồng Tháp", "Tiền Giang"),
    "Cà Mau": ("Cà Mau", "Bạc Liêu"),
    "An Giang": ("An Giang", "Kiên Giang"),
}

OLD_TO_NEW: dict[str, str] = {old: new for new, olds in NEW_TO_OLD.items() for old in olds}


def new_province(old_name: str | None) -> str:
    """Current (2025) province unit for a pre-merger GADM name; unknown/empty names pass through unchanged."""
    if not old_name:
        return old_name or ""
    return OLD_TO_NEW.get(old_name, old_name)


def province_table(source: str = "auto"):
    """grid_id, province (2025 unit), province_old (GADM 63, research only) for every cell; None if no table exists.

    ``source="auto"``: the 34 current units come from OpenStreetMap (ODbL, commercial use allowed; built by
    ``vnfire.ingest.admin_osm``) when ``cell_province_osm.parquet`` exists, else from the GADM lookup.
    ``province_old`` (pre-2025 names) is derived from GADM, whose licence is non-commercial: it is used only for research
    statistics and is dropped when ``VNFIRE_COMMERCIAL=1``.
    """
    import os

    import pandas as pd

    from vnfire.config import V4_STATIC

    commercial = os.environ.get("VNFIRE_COMMERCIAL", "").strip() in ("1", "true", "yes")
    p_osm, p_gadm = V4_STATIC / "cell_province_osm.parquet", V4_STATIC / "cell_province.parquet"
    gadm = None
    if p_gadm.is_file() and not (commercial and source == "auto"):
        t = pd.read_parquet(p_gadm)
        old = t["province_old"] if "province_old" in t else t["province"]
        gadm = pd.DataFrame({"grid_id": t["grid_id"], "province": old.map(new_province), "province_old": old})
    if source == "gadm":
        return gadm
    if p_osm.is_file():
        osm = pd.read_parquet(p_osm)[["grid_id", "province"]]
        if gadm is not None:
            return osm.merge(gadm[["grid_id", "province_old"]], on="grid_id", how="left")
        return osm.assign(province_old=None)
    return gadm
