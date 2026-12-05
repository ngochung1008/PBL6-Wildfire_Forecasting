"""src/core/physics/__init__.py
-----------------------------
Canadian Fire Weather Index (FWI) physics engine and atmospheric moisture helpers.
"""

from ml_pipeline.core.physics.fwi import FWIState, step
from ml_pipeline.core.physics.fwi_engine import FWIEngine
from ml_pipeline.core.physics.weather_utils import rolling_past, vpd_kpa

__all__ = ["FWIEngine", "FWIState", "step", "vpd_kpa", "rolling_past"]
