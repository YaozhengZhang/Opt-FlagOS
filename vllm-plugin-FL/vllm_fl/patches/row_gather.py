# SPDX-License-Identifier: Apache-2.0
"""服务热路径的固定键 gather(天数/沐曦专属,env VLLM_FL_ROW_GATHER=0 可关)。

server_int4_2048.log(4K bench, int4)实测:flag_gems `_index_linearized`
的首次调用是慢步主因。根因(flag_gems index.py 已核实):
LinearizedAdjacentIndexFunction 的代码缓存键里带**完整输入形状**
(inp_shape_...),生成的 kernel 源码又把行数写成字面量;而且生成的
kernel 挂了 `@libtuner(warmup=5, rep=10, key=["M"])`,每个新 M 都要
当场基准一遍。服务期每出现一个新的索引长度,就生成并导入新模块、
编译/调优一个新 kernel——冷编译 ~5.4s,R4 首步实测一次 246.1s
(慢步 cp1 段 246108.4ms,慢步日志紧跟该 M=93 的 miss 行)。

本插件覆盖三处热路径:
- postprocess `hidden_states[logits_indices]`             (2D,bf16,宽 2048)
- _prepare_input_ids `prev_sampled_token_ids[idx, 0]`     (2D,宽 1)
- 调度段 `positions = num_computed_tokens[req_idx] + query_pos`
  (原实现是 4 个按形状生成 kernel 的 flag_gems 调用:索引 / to(int64)
  / add / copy_ 进 positions。本 run 4 次 cp1→pos 停摆(2048/64/147/93
  个 token,5.6-246.1s)每次都恰好是这四连在该形状上的首次调用,但
  日志无法单独归属到其中某一个 op,所以整段换掉,而不是只换索引)
改用普通 triton kernel:行数只进 grid 或做 `do_not_specialize` 运行时
参数——键不随形状变化,每个 (dtype) 组合整个进程只编译一次,服务期
不再付形状税。语义与原实现逐元素一致(内部索引均非负);不满足内核
假设(维数/连续性/索引 dtype)时回退原实现。
"""

from __future__ import annotations

import logging
import os

import torch

from vllm.triton_utils import tl, triton

_BLOCK = 1024
_BLOCK_COL0 = 16

# 目标厂商门(本战役=天数 iluvatar;metax 同走 triton/flag_gems 路径)。
_ALLOWED_VENDORS = ("iluvatar", "metax", "maca")

_logger = logging.getLogger(__name__)

_ENABLED: bool | None = None


def _detect_vendor() -> str:
    """与插件 dispatch 同源判厂商;vendor_name 缺失时退回设备名匹配。"""
    try:
        from vllm.platforms import current_platform

        v = getattr(current_platform, "vendor_name", None)
        if isinstance(v, str) and v:
            return v.lower()
    except Exception:
        pass
    try:
        name = torch.cuda.get_device_name(0).lower()
    except Exception:
        return "unknown"
    for token in _ALLOWED_VENDORS:
        if token in name:
            return token
    return "unknown"


def _enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        env = os.environ.get("VLLM_FL_ROW_GATHER", "1")
        vendor = _detect_vendor()
        _ENABLED = env == "1" and vendor in _ALLOWED_VENDORS
        # 一次性自报,下一次日志直接可判补丁是否生效(server_int4_2048
        # 那次 186 次 index miss 的教训:静默回退无法区分"没部署"和"门关")。
        _logger.warning(
            "[row_gather] enabled=%s vendor_name=%s VLLM_FL_ROW_GATHER=%s",
            _ENABLED,
            vendor,
            env,
        )
    return _ENABLED


def is_enabled() -> bool:
    """对外只读状态(在线调优器据此短路 slot 族)。"""
    return _enabled()


@triton.jit(do_not_specialize=["N", "src_stride0"])
def _gather_rows_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    N,
    src_stride0,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < N
    src_row = tl.load(idx_ptr + row).to(tl.int64)
    v = tl.load(src_ptr + src_row * src_stride0 + col, mask=mask)
    tl.store(out_ptr + row.to(tl.int64) * N + col, v, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _positions_kernel(
    nct_ptr,
    idx_ptr,
    qpos_ptr,
    out_ptr,
    M,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    req = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    v = tl.load(nct_ptr + req, mask=mask).to(tl.int64)
    v += tl.load(qpos_ptr + offs, mask=mask).to(tl.int64)
    tl.store(out_ptr + offs, v, mask=mask)


def gather_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """src[idx],src 为 (T, N) 且尾维连续。"""
    if (
        src.dim() != 2
        or idx.dim() != 1
        or src.stride(1) != 1
        or idx.stride(0) != 1
        or idx.dtype not in (torch.int32, torch.int64)
    ):
        return src[idx]
    m = idx.numel()
    n = src.shape[1]
    if m == 0 or n == 0:
        return src.new_empty((m, n))
    out = src.new_empty((m, n))
    grid = (m, triton.cdiv(n, _BLOCK))
    _gather_rows_kernel[grid](src, idx, out, n, src.stride(0), BLOCK=_BLOCK)
    return out


def gather_col0(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """src[idx, 0],src 为 (R, 1)。"""
    if (
        src.dim() != 2
        or src.shape[1] != 1
        or idx.dim() != 1
        or idx.stride(0) != 1
        or idx.dtype not in (torch.int32, torch.int64)
    ):
        return src[idx, 0]
    m = idx.numel()
    if m == 0:
        return src.new_empty((0,))
    out = src.new_empty((m,))
    _gather_rows_kernel[(m, 1)](src, idx, out, 1, src.stride(0), BLOCK=_BLOCK_COL0)
    return out


def set_positions(
    positions: torch.Tensor,
    nct: torch.Tensor,
    idx: torch.Tensor,
    qpos: torch.Tensor,
    n: int,
) -> None:
    """positions[:n] = nct[idx] + qpos[:n](原索引/to/add/copy 四连)。"""
    if (
        _enabled()
        and positions.dim() == 1
        and positions.stride(0) == 1
        and positions.dtype == torch.int64
        and nct.dim() == 1
        and nct.stride(0) == 1
        and idx.dim() == 1
        and idx.stride(0) == 1
        and idx.dtype in (torch.int32, torch.int64)
        and qpos.dim() == 1
        and qpos.stride(0) == 1
        and n == idx.numel() == qpos.numel()
        and n <= positions.numel()
        and nct.dtype in (torch.int32, torch.int64)
    ):
        if n > 0:
            grid = (triton.cdiv(n, _BLOCK),)
            _positions_kernel[grid](nct, idx, qpos, positions, n, BLOCK=_BLOCK)
        return
    positions[:n] = nct[idx].to(torch.int64) + qpos[:n]


def maybe_gather_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return gather_rows(src, idx) if _enabled() else src[idx]


def maybe_gather_col0(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return gather_col0(src, idx) if _enabled() else src[idx, 0]
