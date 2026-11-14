"""src/backend/core/__init__.py
----------------------------
Thành phần lõi: xác thực artifact manifest và nạp mô hình dự báo cháy rừng.
"""

from .model_registry import ArtifactVerificationRecord, ModelBundle, ModelRegistry, get_model_bundle

__all__ = [
    "ArtifactVerificationRecord",
    "ModelBundle",
    "ModelRegistry",
    "get_model_bundle",
]

