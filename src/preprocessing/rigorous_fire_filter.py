"""src/preprocessing/rigorous_fire_filter.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.data.processing.rigorous_fire_filter`.
"""

import sys
from src.data.processing.rigorous_fire_filter import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
