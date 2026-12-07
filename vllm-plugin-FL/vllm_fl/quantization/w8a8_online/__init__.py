# Copyright (c) 2026 BAAI. All rights reserved.

"""在线 W8A8 量化(沐曦):加载时量化 + mcoplib cutlass_scaled_mm。

激活:VLLM_FL_W8A8_ONLINE=1(钩子在 vendor/metax/patches/w8a8_online.py)。
"""

from .method import (
    OnlineW8A8Config,
    OnlineW8A8LinearMethod,
    is_online_w8a8_enabled,
)

__all__ = [
    "OnlineW8A8Config",
    "OnlineW8A8LinearMethod",
    "is_online_w8a8_enabled",
]
