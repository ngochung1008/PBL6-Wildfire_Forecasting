"""src/config.py
-------------
[Top-level Configuration Facade]
Tái xuất (re-export) toàn bộ cấu hình từ module chuẩn `src.core.config.settings`.
Đảm bảo tính tương thích ngược tuyệt đối (100% backward compatibility) cho toàn bộ codebase.
"""

from src.core.config.settings import *
