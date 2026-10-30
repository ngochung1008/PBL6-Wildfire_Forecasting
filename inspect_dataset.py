"""
Script to comprehensively inspect wildfire and meteorology datasets in the workspace.
"""
import os
import json
import glob
from pathlib import Path
import pandas as pd
import numpy as np

WORKSPACE = Path("d:/pbl6/Wildfire_Forecasting")
STORAGE = WORKSPACE / "storage"

results = {}

def inspect_df(df, name=""):
    info = {
        "name": name,
        "rows": len(df),
        "cols": len(df.columns),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_rate": {c: float(round(df[c].isna().mean() * 100, 2)) for c in df.columns if df[c].isna().sum() > 0},
    }
    # Spatial bounds
    lat_col = next((c for c in ["latitude", "lat", "Lat"] if c in df.columns), None)
    lon_col = next((c for c in ["longitude", "lon", "lng", "Long"] if c in df.columns), None)
    if lat_col and lon_col:
        lat_valid = pd.to_numeric(df[lat_col], errors="coerce").dropna()
        lon_valid = pd.to_numeric(df[lon_col], errors="coerce").dropna()
        info["spatial_bounds"] = {
            "lat_min": float(lat_valid.min()),
            "lat_max": float(lat_valid.max()),
            "lon_min": float(lon_valid.min()),
            "lon_max": float(lon_valid.max()),
            "in_vietnam_box_8_24_102_110": bool(
                lat_valid.min() >= 7.5 and lat_valid.max() <= 24.5 and 
                lon_valid.min() >= 101.5 and lon_valid.max() <= 118.0
            )
        }
    
    # Temporal bounds
    date_col = next((c for c in ["acq_date", "date", "time", "datetime", "timestamp"] if c in df.columns), None)
    if date_col:
        try:
            dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
            if not dates.empty:
                info["temporal_bounds"] = {
                    "start_date": str(dates.min()),
                    "end_date": str(dates.max()),
                    "total_unique_dates": int(dates.dt.date.nunique()),
                    "sample_freq": "daily" if "acq_date" in df.columns else "variable"
                }
        except Exception as e:
            info["temporal_bounds"] = f"Error: {e}"
            
    return info

print("=" * 60)
print("1. SCANNING STORAGE STRUCTURE & DATASETS")
print("=" * 60)

# Check all extensions
exts = [".csv", ".parquet", ".nc", ".geojson", ".shp", ".tif", ".tiff", ".json"]
found_files = {}
for ext in exts:
    matches = list(STORAGE.rglob(f"*{ext}"))
    found_files[ext] = [str(p.relative_to(STORAGE)) for p in matches]
    print(f"Extension {ext}: {len(matches)} files found")

# Check raster / NDVI / DEM
tif_files = list(WORKSPACE.rglob("*.tif")) + list(WORKSPACE.rglob("*.tiff"))
print(f"Total GeoTIFF (.tif/.tiff) in workspace: {len(tif_files)}")

print("\n" + "=" * 60)
print("2. INSPECTING RAW NASA FIRMS (VIIRS & MODIS)")
print("=" * 60)
firms_dir = STORAGE / "raw" / "firms"
if firms_dir.exists():
    csvs = sorted(list(firms_dir.glob("*.csv")))
    print(f"Total FIRMS CSV files: {len(csvs)}")
    # Sample VIIRS 2024 and MODIS 2024
    v24 = firms_dir / "viirs-snpp_2024_vietnam.csv"
    if v24.exists():
        df_v24 = pd.read_csv(v24)
        info_v24 = inspect_df(df_v24, "VIIRS 2024 Vietnam")
        print("VIIRS 2024:", json.dumps(info_v24, indent=2))
    
    m24 = firms_dir / "modis_2024_vietnam.csv"
    if m24.exists():
        df_m24 = pd.read_csv(m24)
        info_m24 = inspect_df(df_m24, "MODIS 2024 Vietnam")
        print("MODIS 2024:", json.dumps(info_m24, indent=2))

print("\n" + "=" * 60)
print("3. INSPECTING ECMWF ERA5 NetCDF FILES")
print("=" * 60)
era5_dir = STORAGE / "raw" / "meteorology" / "ecmwf_era5"
if era5_dir.exists():
    nc_files = sorted(list(era5_dir.glob("*.nc")))
    print(f"Total ERA5 NetCDF files: {len(nc_files)}")
    if nc_files:
        import xarray as xr
        sample_nc = nc_files[0]
        print(f"Inspecting sample NetCDF: {sample_nc.name}")
        try:
            ds = xr.open_dataset(sample_nc)
            print("Variables:", list(ds.data_vars.keys()))
            print("Coords:", list(ds.coords.keys()))
            print("Dims:", dict(ds.sizes))
            if "latitude" in ds.coords and "longitude" in ds.coords:
                print(f"Lat bounds: {float(ds.latitude.min()):.2f} to {float(ds.latitude.max()):.2f}, step: {float(ds.latitude.values[1] - ds.latitude.values[0]):.4f}")
                print(f"Lon bounds: {float(ds.longitude.min()):.2f} to {float(ds.longitude.max()):.2f}, step: {float(ds.longitude.values[1] - ds.longitude.values[0]):.4f}")
            if "time" in ds.coords:
                print(f"Time: {str(ds.time.values[0])} to {str(ds.time.values[-1])}, steps: {len(ds.time)}")
            ds.close()
        except Exception as e:
            print("Error reading NetCDF:", e)

print("\n" + "=" * 60)
print("4. INSPECTING NWP FORECAST FILES")
print("=" * 60)
nwp_dir = STORAGE / "raw" / "meteorology" / "forecast_nwp"
if nwp_dir.exists():
    for jf in nwp_dir.glob("*.json"):
        print(f"File: {jf.name} (size: {jf.stat().st_size / 1024:.1f} KB)")
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                print(f"  Top keys: {list(data.keys())[:10]}")
                if "stations" in data:
                    print(f"  Stations count: {len(data['stations'])}")
                    first_st = next(iter(data['stations'].values()))
                    print(f"  Sample station keys: {list(first_st.keys())}")
                    if "forecast" in first_st and first_st["forecast"]:
                        print(f"  Forecast horizons count: {len(first_st['forecast'])}")
                        print(f"  Sample forecast record: {first_st['forecast'][0]}")
                if "grid" in data:
                    print(f"  Grid points count: {len(data['grid'])}")
                    if data['grid']:
                        print(f"  Sample grid point: {data['grid'][0]}")
        except Exception as e:
            print(f"  Error reading {jf.name}: {e}")

print("\n" + "=" * 60)
print("5. INSPECTING SPATIAL GIS GEOJSON")
print("=" * 60)
gis_dir = STORAGE / "raw" / "spatial_gis"
if gis_dir.exists():
    import geopandas as gpd
    for gf in gis_dir.glob("*.geojson"):
        try:
            gdf = gpd.read_file(gf)
            print(f"GeoJSON: {gf.name}")
            print(f"  Features count: {len(gdf)}")
            print(f"  CRS: {gdf.crs}")
            print(f"  Total bounds: {gdf.total_bounds}")
            print(f"  Columns: {list(gdf.columns)}")
            print(f"  Sample names: {list(gdf['name'].dropna().head(5)) if 'name' in gdf.columns else 'N/A'}")
        except Exception as e:
            print(f"  Error reading {gf.name}: {e}")

print("\n" + "=" * 60)
print("6. INSPECTING PROCESSED & SPLITS DATASETS")
print("=" * 60)
proc_dir = STORAGE / "processed"
for pf in ["vietnam_wildfire_100pct_real_ecmwf_gfs_dataset.csv", "vietnam_wildfire_cleaned_all.csv", "vietnam_wildfire_real_era5_dataset.csv"]:
    p = proc_dir / pf
    if p.exists():
        df = pd.read_csv(p)
        info = inspect_df(df, pf)
        print(f"\nFile: {pf}")
        print(f"  Rows: {info['rows']:,}, Cols: {info['cols']}")
        print(f"  Columns: {info['columns']}")
        if "spatial_bounds" in info:
            print(f"  Spatial Bounds: {info['spatial_bounds']}")
        if "temporal_bounds" in info:
            print(f"  Temporal Bounds: {info['temporal_bounds']}")
        if "is_fire" in df.columns:
            print(f"  Target 'is_fire' distribution: {dict(df['is_fire'].value_counts())}")
        if "danger_level" in df.columns:
            print(f"  Target 'danger_level' distribution: {dict(df['danger_level'].value_counts())}")

splits_dir = proc_dir / "splits"
if splits_dir.exists():
    for sf in ["train_dataset.csv", "val_dataset.csv", "test_dataset.csv"]:
        p = splits_dir / sf
        if p.exists():
            df = pd.read_csv(p)
            target_col = "target" if "target" in df.columns else ("is_fire" if "is_fire" in df.columns else None)
            target_dist = dict(df[target_col].value_counts()) if target_col else "None"
            print(f"\nSplit: {sf} | Rows: {len(df):,} | Target dist: {target_dist}")
            print(f"  Columns: {list(df.columns)}")
            lat_col = next((c for c in ["latitude", "lat"] if c in df.columns), None)
            lon_col = next((c for c in ["longitude", "lon"] if c in df.columns), None)
            if lat_col and lon_col:
                print(f"  Lat: {df[lat_col].min():.2f} - {df[lat_col].max():.2f} | Lon: {df[lon_col].min():.2f} - {df[lon_col].max():.2f}")

print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60)
