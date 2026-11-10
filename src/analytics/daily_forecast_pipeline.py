"""src/analytics/daily_forecast_pipeline.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.ai.pipelines.daily_forecast_pipeline`.
"""

import sys
from src.ai.pipelines.daily_forecast_pipeline import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
