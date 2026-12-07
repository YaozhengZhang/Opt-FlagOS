# Copyright (c) 2026 BAAI. All rights reserved.

"""
Iluvatar normalization operator implementation.

2026-10-09 取证:flagos triton rms_norm 每 decode 步产整行 NaN
(lm_head x_nan=2048 实锤,其余全部 GEMM 零命中——毒出生在 norm),
弃用;torch fp32+分块归约版实测 T64W8 20 题 100%。

2026-10-10 性能终态:单 kernel 融合 triton 版(本文件默认路径):
load bf16 → 寄存器内 fp32 分块归约(256 宽两段 sum,与 torch 验证版
同构,躲开平台宽归约缺陷构型)→ rsqrt → 乘回 → store,一个 launch
完成,残差加与权重乘一并融合。triton 不可用或非常规形状时回落
_rms_norm_torch_iluvatar(与 triton 版严格同构:同为分块归约、同为
原地更新 residual,零行为漂移)。

语义契约(vllm fused_add_rms_norm 同款):
- residual 原地更新为 (x+residual) 舍入到原 dtype 的值;
- 归一化用未舍入的 fp32 和计算(与 vllm 原生实现一致);
- 权重乘在降回原 dtype 之后(与 vllm 原生实现一致)。
"""

from __future__ import annotations

from typing import Optional, Union

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

_CHUNK = 256  # 分块归约宽度:避开平台宽归约缺陷构型


if _HAS_TRITON:

    @triton.jit
    def _rms_norm_fused_kernel(
        X,
        Y,
        R,
        W,
        eps,
        H,
        BLOCK_H: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
    ):
        """融合 RMSNorm:residual 加 + fp32 分块归约 + rsqrt + 权重乘。"""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(X + row * H + offs, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        if HAS_RESIDUAL:
            r = tl.load(R + row * H + offs, mask=mask, other=0.0)
            rf = xf + r.to(tl.float32)
            # 隐式转换按 R 的 dtype 舍入(fp32→R.dtype),不假设 R 与 X
            # 同 dtype;xf 保持未舍入 fp32 供归一化(与 vllm 原生一致)
            tl.store(R + row * H + offs, rf, mask=mask)
            xf = rf
        # 分块归约:先按 CHUNK 求和、再按块数求和——两个短归约取代
        # 一个宽归约(与 torch 验证版同构,平台宽归约缺陷规避)。
        # 注:H ≤ CHUNK 时 CHUNK=BLOCK_H、N_CHUNKS=1,退化为单段
        # ≤256 宽归约——仍在安全区,模型 hidden 均 ≥2048 不走此路。
        xr = tl.reshape(xf, (N_CHUNKS, CHUNK))
        sumsq = tl.sum(xr * xr, axis=1)
        sumsq = tl.sum(sumsq, axis=0)
        inv = 1.0 / tl.sqrt(sumsq / H + eps)
        y = (xf * inv).to(X.dtype.element_ty)
        if HAS_WEIGHT:
            w = tl.load(W + offs, mask=mask, other=0.0)
            y = y * w
        tl.store(Y + row * H + offs, y, mask=mask)


def _rms_norm_torch_iluvatar(
    obj,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """torch 版(T64W8 20 题 100% 的验证版数学)。

    与 triton 版严格同构:residual 原地更新(copy_ 写入舍入值,
    归一化用未舍入 fp32 和);归约恒为分块(不足 CHUNK 宽先零填充,
    不回落宽归约)。
    """
    weight = obj.weight
    epsilon = obj.variance_epsilon
    orig_dtype = x.dtype

    if residual is not None:
        xf = x.to(torch.float32) + residual.to(torch.float32)
        residual.copy_(xf.to(orig_dtype))
    else:
        xf = x.to(torch.float32)

    w = xf.shape[-1]
    pad = (-w) % _CHUNK
    if pad:
        # 零填充到 CHUNK 倍数:0²=0 不影响平方和,均值仍除以原宽 w
        xf = torch.nn.functional.pad(xf, (0, pad))
    w_p = xf.shape[-1]
    xr = xf.reshape(*xf.shape[:-1], w_p // _CHUNK, _CHUNK)
    sumsq = xr.pow(2).sum(-1).sum(-1, keepdim=True)

    inv = torch.rsqrt(sumsq / float(w) + epsilon)
    # 切回原宽再乘权重(pad 只服务于归约分块;pad=0 时是无拷贝视图)
    out = (xf * inv).to(orig_dtype)[..., :w]
    if weight is not None:
        out = out * weight

    if residual is not None:
        return out, residual
    return out


def rms_norm_iluvatar(
    obj,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """
    RMS normalization: fused triton (fp32 + chunked reduction),
    torch fallback for exotic shapes / missing triton.

    Args:
        obj: The calling obj (e.g., RMSNorm layer)
        x: Input tensor
        residual: Optional residual tensor

    Returns:
        Normalized tensor, or tuple of (normalized, residual) if residual is provided
    """
    if not _HAS_TRITON or x.dim() != 2:
        return _rms_norm_torch_iluvatar(obj, x, residual)

    weight = obj.weight
    epsilon = float(obj.variance_epsilon)
    n_rows, H = x.shape
    if not x.is_contiguous():
        x = x.contiguous()
    if residual is not None and not residual.is_contiguous():
        residual = residual.contiguous()
    if weight is not None and not weight.is_contiguous():
        weight = weight.contiguous()

    out = torch.empty_like(x)
    BLOCK_H = triton.next_power_of_2(H)
    CHUNK = min(_CHUNK, BLOCK_H)
    N_CHUNKS = BLOCK_H // CHUNK
    # residual/weight 为 None 时传 x 占位,内核由 HAS_* 跳过加载
    _rms_norm_fused_kernel[(n_rows,)](
        x,
        out,
        residual if residual is not None else x,
        weight if weight is not None else x,
        epsilon,
        H,
        BLOCK_H=BLOCK_H,
        CHUNK=CHUNK,
        N_CHUNKS=N_CHUNKS,
        HAS_RESIDUAL=residual is not None,
        HAS_WEIGHT=weight is not None,
        num_warps=4 if BLOCK_H <= 2048 else 8,
    )

    if residual is not None:
        return out, residual
    return out
