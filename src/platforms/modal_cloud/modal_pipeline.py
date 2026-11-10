"""src/platforms/modal_cloud/modal_pipeline.py
-------------------
[Backward-compatible Facade]
Module tương thích ngược - Tái xuất (re-export) toàn bộ API từ: `src.ai.pipelines.modal_pipeline`.
"""

import sys
from src.ai.pipelines.modal_pipeline import *

if __name__ == '__main__':
    if 'main' in globals():
        sys.exit(globals()['main']())
    elif 'start_server' in globals():
        globals()['start_server']()
