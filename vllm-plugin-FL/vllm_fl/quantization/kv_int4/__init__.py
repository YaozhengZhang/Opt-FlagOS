"""KV int4(K4V4)模式开关:env VLLM_FL_KV_INT4=1 启用。
dispatch 各分支前置判断,见 flaggems/impl/attention.py 与 iluvatar.py。"""
import os

KV_INT4_ENV_VAR = "VLLM_FL_KV_INT4"


def is_kv_int4_enabled() -> bool:
    return os.environ.get(KV_INT4_ENV_VAR) == "1"
