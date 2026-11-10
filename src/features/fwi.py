"""src/features/fwi.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.ai.features.fwi`.
"""

import sys
from src.ai.features.fwi import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
