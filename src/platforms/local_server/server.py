"""src/platforms/local_server/server.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.presentation.web.server`.
"""

import sys
from src.presentation.web.server import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
