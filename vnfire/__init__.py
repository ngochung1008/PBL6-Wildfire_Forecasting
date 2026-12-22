"""vnfire — VN Fire Forecasting v4 core package.

Clean, leakage-safe re-implementation of the forecasting core:
  * daily cube of real observations (ERA5-Land full-day, FIRMS VIIRS S-NPP labels, cultural calendar)
  * as-of multi-lead forecasting (lead 1..90 days) that never looks past the as-of date
  * 1 km downscaling of 0.10° probabilities
  * honest evaluation (natural distribution, baselines, skill-vs-lead)
  * daily operations on Modal (Asia/Ho_Chi_Minh time)

All dates inside this package are **Vietnam local calendar dates (UTC+7)** unless a name ends in ``_utc``.
"""

__version__ = "4.0.0"
