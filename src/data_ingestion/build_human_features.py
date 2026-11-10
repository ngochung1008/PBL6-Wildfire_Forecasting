"""src/data_ingestion/build_human_features.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.data.ingestion.build_human_features`.
"""

import sys
from src.data.ingestion.build_human_features import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
