# Copyright (c) 2026 BAAI. All rights reserved.

"""沐曦在线 W8A8 量化方法。

per-channel 对称 int8 权重 + 动态 per-token int8 激活(官方 w8a8 同款语义)。
权重存储布局:[N,K] 行主序 int8(weight_q);调用时 .t() 得到列主序 [K,N]
(stride(0)=1)——沐曦 cutlass_scaled_mm 要求的布局(探针 7 轮定案:
行主序喂入既慢又错;列主序误差 51-64 = bf16 噪声级、decode 快 1.5-2.2×)。
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)

# 0.24 真机上 set_weight_attrs 不在 quantization.utils(首跑 ImportError 实证),
# replace_parameter 用官方实现(存在时),两者都带本地兜底,不赌 vLLM 内部接口位置。
try:
    from vllm.model_executor.layers.quantization.utils import replace_parameter
except ImportError:  # noqa: BLE001

    def replace_parameter(module: torch.nn.Module, name: str,
                          new_param: Parameter) -> None:
        if name in module._parameters:
            del module._parameters[name]
        module.register_parameter(name, new_param)


def _set_weight_attrs(weight: Parameter, attrs: dict) -> None:
    for key, value in attrs.items():
        setattr(weight, key, value)


def is_online_w8a8_enabled() -> bool:
    return os.environ.get("VLLM_FL_W8A8_ONLINE") == "1"


class OnlineW8A8LinearMethod(QuantizeMethodBase):
    """在线 W8A8:create_weights 建 bf16 权重,加载后量化,apply 走沐曦内核。"""

    def __init__(self, quant_config: QuantizationConfig) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight_loader = extra_weight_attrs.get("weight_loader")
        # 诊断打印(定位 param 与 checkpoint 形状错位,定位后删):
        # 真机 checkpoint 是合并 qkv,断言失败说明这里算出的形状与 checkpoint 不符
        prefix = getattr(layer, "prefix", "")
        if "qkv" in prefix or "gate_up" in prefix:
            print(f"[w8a8-online][diag] create_weights {prefix}: "
                  f"in_part={input_size_per_partition} "
                  f"out_parts={list(output_partition_sizes)} "
                  f"in={input_size} out={output_size} dtype={params_dtype}",
                  flush=True)
        output_size_per_partition = sum(output_partition_sizes)
        # bf16 权重照常从 checkpoint 加载(键名不变,weight_loader 原样转发)
        weight = Parameter(
            torch.empty(output_size_per_partition,
                        input_size_per_partition,
                        dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)
        # input_dim/output_dim 与标准 UnquantizedLinearMethod 一致:
        # MergedColumnParallelLinear 的 weight_loader 靠 output_dim 切分 q/k/v 分区
        _set_weight_attrs(weight, {
            "weight_loader": weight_loader,
            "input_dim": 1,
            "output_dim": 0,
        })
        # 量化产物占位:process_weights_after_loading 填充
        layer.register_parameter(
            "weight_q",
            Parameter(
                torch.empty(output_size_per_partition,
                            input_size_per_partition,
                            dtype=torch.int8,
                            device=weight.device),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "weight_scale",
            Parameter(
                torch.empty(output_size_per_partition,
                            dtype=torch.float32,
                            device=weight.device),
                requires_grad=False,
            ),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.detach()
        if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"在线 W8A8 不支持权重 dtype {w.dtype}")
        # per-channel 对称量化:scale = absmax/127。
        # 沐曦运行时除法已验证精确(探针 max_rel=1.2e-7),无需 Newton 防御。
        amax = w.abs().amax(dim=1, keepdim=True)
        inv_scale = torch.where(amax > 0.0, 127.0 / amax,
                                torch.zeros_like(amax))
        q = (w.float() * inv_scale.float()).round().clamp(-128.0, 127.0)
        q = q.to(torch.int8)
        scale = torch.where(amax > 0.0, amax / 127.0,
                            torch.zeros_like(amax)).reshape(-1)
        scale = scale.to(torch.float32)
        replace_parameter(layer, "weight_q",
                          Parameter(q.contiguous(), requires_grad=False))
        replace_parameter(layer, "weight_scale",
                          Parameter(scale.contiguous(), requires_grad=False))
        # 释放 bf16 权重(权重显存减半)
        replace_parameter(
            layer,
            "weight",
            Parameter(torch.empty(0, device=w.device, dtype=w.dtype),
                      requires_grad=False),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1]).contiguous()
        # 动态 per-token 对称 int8 量化:纯 torch 内联,编译安全。
        # (dispatch CachedOp 的初始化 RLock 进不了 dynamo 编译区,真机已踩;
        #  语义与官方 dispatch 量化完全一致:absmax/127、round-half-even、clamp,
        #  沐曦运行时除法已验证精确 max_rel=1.2e-7。)
        amax = x_2d.abs().amax(dim=-1, keepdim=True)
        inv_scale = torch.where(amax > 0.0, 127.0 / amax,
                                torch.zeros_like(amax))
        x_q = (x_2d.float() * inv_scale.float()).round().clamp(
            -128.0, 127.0).to(torch.int8)
        x_s = (amax / 127.0).to(torch.float32).contiguous()
        n = layer.weight_q.shape[0]
        out = torch.empty(x_2d.shape[0], n, dtype=x_2d.dtype,
                          device=x_2d.device)
        try:
            # 沐曦正解内核:out-place,列主序 b(stride(0)=1)
            torch.ops._C.cutlass_scaled_mm(
                out, x_q, layer.weight_q.t(), x_s, layer.weight_scale, None)
        except Exception:  # noqa: BLE001 —— 内核缺失/形状不支持时回退
            from flag_gems import scaled_mm

            out = scaled_mm(x_q, layer.weight_q.t().contiguous(), x_s,
                            layer.weight_scale, out_dtype=x_2d.dtype)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.reshape(*original_shape[:-1], n)


class OnlineW8A8Config(QuantizationConfig):
    """在线 W8A8 量化配置:全部 LinearBase 走 OnlineW8A8LinearMethod。

    其余层(MoE/FusedMoE/Embedding)get_quant_method 返回 None,不量化。
    """

    def __init__(self) -> None:
        # 0.24 的 QuantizationConfig.__init__ 是抽象方法,子类必须显式定义
        pass

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str = "",
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            return OnlineW8A8LinearMethod(self)
        return None

    def get_name(self) -> str:
        return "online-w8a8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OnlineW8A8Config":
        raise NotImplementedError("在线 W8A8 不需要 checkpoint 量化配置文件")


__all__ = [
    "OnlineW8A8Config",
    "OnlineW8A8LinearMethod",
    "is_online_w8a8_enabled",
]
