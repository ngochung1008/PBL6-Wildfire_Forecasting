"""
Data Ingestion Package for Wildfire Forecasting System.
Handles multi-modal automated fetching for NASA FIRMS, ECMWF ERA5, NOAA GFS, and GIS layers.
"""

__all__ = ["FIRMSDownloader", "download_firms_vietnam"]


def __getattr__(name):
    if name in ("FIRMSDownloader", "download_firms_vietnam"):
        from .download_firms import FIRMSDownloader, download_firms_vietnam
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
