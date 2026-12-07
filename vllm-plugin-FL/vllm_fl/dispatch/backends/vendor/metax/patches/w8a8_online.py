# Copyright (c) 2026 BAAI. All rights reserved.

"""在线 W8A8 激活钩子(补丁点 C:LinearBase.__init__ 包装)。

VLLM_FL_W8A8_ONLINE=1 且层未收到量化配置(bf16 场景 quant_config=None)时,
把 quant_config 替换为 OnlineW8A8Config —— 全部 LinearBase(qkv/o_proj/
gate_up/down/lm_head)在构造时必经此点,与 loader 内部路径无关。
沐曦平台钩子:import 即安装,幂等,多进程安全。
"""

import logging
import os

logger = logging.getLogger(__name__)

_PATCHED = False


def install_online_w8a8_hook() -> bool:
    global _PATCHED
    if _PATCHED:
        return False
    from vllm.model_executor.layers.linear import LinearBase

    original_init = LinearBase.__init__

    def patched_init(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        skip_bias_add: bool = False,
        params_dtype=None,
        quant_config=None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        if quant_config is None and os.environ.get("VLLM_FL_W8A8_ONLINE") == "1":
            from vllm_fl.quantization.w8a8_online.method import OnlineW8A8Config

            quant_config = OnlineW8A8Config()
        return original_init(
            self,
            input_size,
            output_size,
            bias=bias,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )

    LinearBase.__init__ = patched_init
    _PATCHED = True
    logger.info("[w8a8-online] 钩子已安装(LinearBase.__init__ 包装)")
    return True


install_online_w8a8_hook()
