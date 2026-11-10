"""src/data_ingestion/download_modis_fire.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.data.ingestion.download_modis_fire`.
"""

import sys
from src.data.ingestion.download_modis_fire import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
