"""configs/benchmark_ground_truth.py
---------------------------------
[Facade Forwarder]
Re-export danh sách các nguồn nhiệt tĩnh, công nghiệp và đốt đồng rơm rạ từ `src.core.constants`.
Đảm bảo tính tương thích ngược cho các script cũ.
"""

from src.core.constants import CONFIRMED_NEGATIVE_SOURCES

__all__ = ["CONFIRMED_NEGATIVE_SOURCES"]
