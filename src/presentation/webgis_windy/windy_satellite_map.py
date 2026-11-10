"""src/presentation/webgis_windy/windy_satellite_map.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.presentation.maps.windy_satellite_map`.
"""

import sys
from src.presentation.maps.windy_satellite_map import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
