"""src/presentation/static_eda/static_plots.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.presentation.plots.static_plots`.
"""

import sys
from src.presentation.plots.static_plots import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
