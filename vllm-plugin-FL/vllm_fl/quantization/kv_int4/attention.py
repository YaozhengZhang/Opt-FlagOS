"""int4 KV 缓存的 Triton 注意力 kernel(独立并行路径)。

两个 kernel(decode + prefill,prefill 在 Task 5 加入本文件):
- _int4_attention_decode_kernel:纯 decode(q_len=1),每 program 管一个
  (seq, kv head),TILE 分块循环。骨架 = 单段串行 S=1 路径(已验证
  构型),差异:K/V 数据半宽加载(4-bit 打包字节)+ nibble unpack +
  反量化 q*scale+min(q ∈ [0,15] 无符号)。
- 无 split(64 并发下 split 是负资产,已判)、无热窗(R=0 官方路径)、
  无 DBG、无 V_BF16——官方路径子集,砍掉全部实验分支(YAGNI)。

计算精度:反量化在 q 的原生 dtype(bf16)里做,tl.dot 走 bf16 tensor core
+ fp32 累加,softmax 的 m/l/exp 保持 fp32。
Hadamard 旋转(int4 唯一路径):写路径把 K/V 旋转后量化,读路径 prologue
对 q 做同款旋转、epilogue 还原(点积不变)。
"""
from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

from vllm_fl.quantization.kv_int4.ops import (
    GROUP_SIZE,
    SCALE_BYTES,
    _hadamard_rotate,
    rotation_enabled,
)


def _env_int(name: str, default: int) -> int:
    """真机参数扫描用：环境变量覆盖，无需改代码。"""
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


# decode 的 dot 大块切法:每次 dot 的 KV 行数。默认 64 = 官方 4K/16K
# bench 实测赢家(2026-10-20 四轮);env 可覆盖做参数扫描。
DECODE_TILE = _env_int("VLLM_FL_KV_INT4_DECODE_TILE", 64)
# chunk 循环软件流水级数(1 = 不流水)
DECODE_STAGES = _env_int("VLLM_FL_KV_INT4_DECODE_STAGES", 2)


def _require_pow2(name: str, value: int) -> None:
    """tl.arange 的长度必须是 2 的幂（Triton 硬约束）。"""
    assert value >= 1 and value & (value - 1) == 0, (
        f"KV int4: {name}={value} 必须是 2 的幂（tl.arange 的硬约束）"
    )


@triton.jit
def _int4_attention_decode_kernel(
    query_ptr,          # [num_tokens, H_q, head_size],decode 时每 seq 1 个 token
    key_cache_ptr,      # int8*:每页 HND 4-bit 打包数据面 + page-local scale 面
    value_cache_ptr,    # int8* 同上
    block_table_ptr,    # int32* [num_seqs, max_blocks_per_seq]
    seq_lens_ptr,       # int32* [num_seqs]
    output_ptr,         # [num_tokens, H_q, head_size]
    softmax_scale,      # float32 标量
    NUM_BLOCKS_TOTAL,   # 运行时标量(大值 constexpr 触发平台编译 bug)
    head_size: tl.constexpr,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BPB,                # block_table 每行长度(运行时标量)
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,      # 每次 dot 的 KV 行数
    BLOCK_D: tl.constexpr,
    G: tl.constexpr,         # 分组数 = head_size // 64
    GROUP_SIZE: tl.constexpr,
    Q_PAD: tl.constexpr,     # Q 补齐行数 = max(16, 2 次幂 >= R)
    STAGES: tl.constexpr,    # chunk 循环软件流水级数
    ROTATE: tl.constexpr,
    LOG2_D: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
):
    """int4 decode(单段串行 S=1 路径,已验证构型)。

    差异仅三处:K/V 数据加载宽度减半 + nibble unpack(join/trans/reshape,
    与打包的偶低奇高配对)+ 反量化公式 q*scale+min(q ∈ [0,15] 无符号)。
    赐福 dot、online softmax、epilogue 全部沿用已验证构型。
    """
    seq_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    PAGE_BYTES: tl.constexpr = BLOCK * H_kv * (head_size // 2 + G * 8)
    PAGE_DATA_BYTES: tl.constexpr = BLOCK * H_kv * (head_size // 2)
    TILE_BLOCKS: tl.constexpr = TILE // BLOCK

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    num_blocks = tl.cdiv(seq_len, BLOCK)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_size
    d2_offs = tl.arange(0, BLOCK_D // 2)
    d2_mask = d2_offs < head_size // 2
    q_offs_pad = tl.arange(0, Q_PAD)

    # ---- 加载 Q ----
    q_base = (
        seq_idx * (H_q * head_size)
        + kv_head_idx * (num_queries_per_kv * head_size)
    )
    q = tl.load(
        query_ptr + q_base + q_offs_pad[:, None] * head_size + d_offs[None, :],
        mask=(q_offs_pad[:, None] < num_queries_per_kv) & d_mask[None, :],
        other=0.0,
    )
    if ROTATE:
        q = _hadamard_rotate(q, Q_PAD, BLOCK_D, LOG2_D, INV_SQRT_D).to(q.dtype)

    softmax_scale_log2 = softmax_scale * 1.4426950408889634
    m = tl.full([Q_PAD], float("-inf"), tl.float32)
    l = tl.zeros([Q_PAD], tl.float32)
    acc = tl.zeros([BLOCK_D, Q_PAD], tl.float32)

    r_offs = tl.arange(0, TILE)
    bt_offs = tl.arange(0, TILE_BLOCKS)
    sb_offs = tl.arange(0, 4)
    g_offs = tl.arange(0, G)

    q_t = tl.trans(q)

    chunk_start = 0
    chunk_end = tl.cdiv(num_blocks, TILE_BLOCKS)
    n_chunks_this = chunk_end

    prefetch_bt = tl.load(
        block_table_ptr + seq_idx * BPB + bt_offs,
        mask=bt_offs < num_blocks,
        other=0,
    )
    for chunk_i in tl.range(chunk_start, chunk_end, num_stages=STAGES):
        bt8 = prefetch_bt
        if chunk_i + 1 < chunk_end:
            prefetch_bt = tl.load(
                block_table_ptr + seq_idx * BPB
                + (chunk_i + 1) * TILE_BLOCKS + bt_offs,
                mask=((chunk_i + 1) * TILE_BLOCKS + bt_offs) < num_blocks,
                other=0,
            )
        bt_r = tl.reshape(
            tl.broadcast_to(bt8[:, None], (TILE_BLOCKS, BLOCK)), (TILE,)
        )
        b_in = r_offs % BLOCK
        abs_row = chunk_i * TILE + r_offs
        row_mask = abs_row < seq_len

        # ---- K tile:int4 打包字节 [TILE, BLOCK_D//2] + nibble unpack ----
        _k_row = (
            bt_r * PAGE_BYTES
            + kv_head_idx * (BLOCK * (head_size // 2))
            + b_in * (head_size // 2)
        )
        k_bytes = tl.load(
            tl.max_contiguous(
                tl.multiple_of(
                    key_cache_ptr + _k_row[:, None] + d2_offs[None, :],
                    [head_size // 2, 1],
                ),
                [1, head_size // 2],
            ),
            mask=row_mask[:, None] & d2_mask[None, :],
            other=0,
        )  # [TILE, BLOCK_D//2] int8
        # unpack:偶元素(2c)=低 nibble、奇元素(2c+1)=高 nibble(与写侧配对)
        k_q = tl.reshape(
            tl.join(
                k_bytes.to(tl.int32) & 0x0F, (k_bytes.to(tl.int32) >> 4) & 0x0F
            ),
            (TILE, BLOCK_D),
        ).to(tl.float32)
        # scale/min:每行 G*8 字节 = scale[G] + min[G](字节装配,
        # ① 探针已证 i32 view 更慢,用现役写法)
        k_row2 = (kv_head_idx * BLOCK + b_in[:, None]) * (G * 8)  # [TILE, 1]
        k_sbase = (
            bt_r[:, None] * PAGE_BYTES + PAGE_DATA_BYTES
            + k_row2 + g_offs[None, :] * 4
        )  # [TILE, G]
        _sm = tl.reshape(
            row_mask[:, None] & (g_offs[None, :] >= 0), (TILE * G,)
        )
        k_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        key_cache_ptr
                        + tl.reshape(k_sbase, (TILE * G,))[:, None]
                        + sb_offs[None, :],
                        [4, 1],
                    ),
                    [G, 4],
                ),
                mask=_sm[:, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF  # [TILE*G, 4]
        k_scale = tl.reshape(
            tl.sum(k_bytes << (sb_offs[None, :] * 8), axis=1).to(
                tl.float32, bitcast=True
            ),
            (TILE, G),
        )
        kmin_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        key_cache_ptr
                        + tl.reshape(k_sbase + G * 4, (TILE * G,))[:, None]
                        + sb_offs[None, :],
                        [4, 1],
                    ),
                    [G, 4],
                ),
                mask=_sm[:, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF
        k_min = tl.reshape(
            tl.sum(kmin_bytes << (sb_offs[None, :] * 8), axis=1).to(
                tl.float32, bitcast=True
            ),
            (TILE, G),
        )
        # 非对称反量化:deq = q * scale + min(q ∈ [0,15] 无符号)
        k = (
            tl.reshape(k_q, (TILE, G, GROUP_SIZE)) * k_scale[:, :, None]
            + k_min[:, :, None]
        ).to(q.dtype)
        k = tl.reshape(k, (TILE, BLOCK_D))

        # ---- V tile:[BLOCK_D//2, TILE] 打包字节 + unpack(转置方向)----
        _v_row = (
            bt_r * PAGE_BYTES
            + kv_head_idx * (BLOCK * (head_size // 2))
            + b_in * (head_size // 2)
        )
        v_bytes = tl.load(
            tl.max_contiguous(
                tl.multiple_of(
                    value_cache_ptr + _v_row[None, :] + d2_offs[:, None],
                    [1, head_size // 2],
                ),
                [head_size // 2, 1],
            ),
            mask=row_mask[None, :] & d2_mask[:, None],
            other=0,
        )  # [BLOCK_D//2, TILE] int8
        v_q = tl.reshape(
            tl.trans(
                tl.join(
                    v_bytes.to(tl.int32) & 0x0F,
                    (v_bytes.to(tl.int32) >> 4) & 0x0F,
                ),
                (0, 2, 1),
            ),
            (BLOCK_D, TILE),
        ).to(tl.float32)
        v_row = (kv_head_idx * BLOCK + b_in[:, None, None]) * (G * 8)
        v_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        value_cache_ptr + bt_r[:, None, None] * PAGE_BYTES
                        + PAGE_DATA_BYTES + v_row
                        + g_offs[None, :, None] * 4
                        + sb_offs[None, None, :],
                        [16, 4, 1],
                    ),
                    [1, G, 4],
                ),
                mask=row_mask[:, None, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF
        v_scale = tl.sum(v_bytes << (sb_offs[None, None, :] * 8), axis=2).to(
            tl.float32, bitcast=True
        )  # [TILE, G]
        vmin_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        value_cache_ptr + bt_r[:, None, None] * PAGE_BYTES
                        + PAGE_DATA_BYTES + v_row + G * 4
                        + g_offs[None, :, None] * 4
                        + sb_offs[None, None, :],
                        [16, 4, 1],
                    ),
                    [1, G, 4],
                ),
                mask=row_mask[:, None, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF
        v_min = tl.sum(vmin_bytes << (sb_offs[None, None, :] * 8), axis=2).to(
            tl.float32, bitcast=True
        )  # [TILE, G]
        v_t = (
            tl.reshape(v_q, (G, GROUP_SIZE, TILE))
            * tl.trans(v_scale)[:, None, :]
            + tl.trans(v_min)[:, None, :]
        ).to(q.dtype)
        v_t = tl.reshape(v_t, (BLOCK_D, TILE))

        # ---- scores + online softmax ----
        scores_t = tl.dot(k, q_t) * softmax_scale_log2
        scores_t = tl.where(row_mask[:, None], scores_t, float("-inf"))
        if (chunk_i == chunk_end - 1) & (n_chunks_this > 1):
            p_t = tl.exp2(scores_t - m[None, :])
            p_t = tl.where(row_mask[:, None], p_t, 0.0)
            l += tl.sum(p_t, axis=0)
            p_cast = p_t.to(q.dtype)
            acc += tl.dot(v_t, p_cast)
        else:
            m_block = tl.max(scores_t, axis=0)
            m_new = tl.maximum(m, m_block)
            p_t = tl.exp2(scores_t - m_new[None, :])
            p_t = tl.where(row_mask[:, None], p_t, 0.0)
            l_block = tl.sum(p_t, axis=0)
            alpha = tl.exp2(m - m_new)
            l = l * alpha + l_block
            p_cast = p_t.to(q.dtype)
            acc = acc * alpha[None, :] + tl.dot(v_t, p_cast)
            m = m_new

    # ---- epilogue ----
    l_inv = 1.0 / l
    l_inv = l_inv * (2.0 - l * l_inv)
    l_inv = l_inv * (2.0 - l * l_inv)
    l_inv = l_inv * (2.0 - l * l_inv)
    out = tl.trans(acc * l_inv[None, :])
    if ROTATE:
        out = _hadamard_rotate(out, Q_PAD, BLOCK_D, LOG2_D, INV_SQRT_D)
    tl.store(
        output_ptr + q_base + q_offs_pad[:, None] * head_size + d_offs[None, :],
        out,
        mask=(q_offs_pad[:, None] < num_queries_per_kv) & d_mask[None, :],
    )


def int4_attention_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    softmax_scale: float,
) -> None:
    """int4 decode 注意力(单 seq 单 token,grid (num_seqs, H_kv))。

    无 split(64 并发下 split 是负资产,已判)、无热窗(R=0 官方路径)。
    """
    num_seqs, H_q, head_size = query.shape
    _, BLOCK, H_kv, padded = key_cache.shape
    G = head_size // GROUP_SIZE
    assert padded == head_size // 2 + G * 2 * SCALE_BYTES
    assert head_size & (head_size - 1) == 0
    num_queries_per_kv = H_q // H_kv
    _require_pow2("num_queries_per_kv (H_q//H_kv)", num_queries_per_kv)
    BLOCK_D = triton.next_power_of_2(head_size)
    _require_pow2("TILE (VLLM_FL_KV_INT4_DECODE_TILE)", DECODE_TILE)
    Q_PAD = max(16, triton.next_power_of_2(num_queries_per_kv))
    rotate = rotation_enabled(head_size)
    log2_d = head_size.bit_length() - 1 if rotate else 0
    inv_sqrt_d = 1.0 / math.sqrt(head_size) if rotate else 1.0
    _int4_attention_decode_kernel[(num_seqs, H_kv)](
        query,
        key_cache,
        value_cache,
        block_table.to(torch.int32),
        seq_lens.to(torch.int32),
        output,
        softmax_scale,
        NUM_BLOCKS_TOTAL=key_cache.shape[0],
        head_size=head_size,
        H_q=H_q,
        H_kv=H_kv,
        num_queries_per_kv=num_queries_per_kv,
        BPB=block_table.shape[1],
        BLOCK=BLOCK,
        TILE=DECODE_TILE,
        BLOCK_D=BLOCK_D,
        G=G,
        GROUP_SIZE=GROUP_SIZE,
        Q_PAD=Q_PAD,
        STAGES=DECODE_STAGES,
        ROTATE=rotate,
        LOG2_D=log2_d,
        INV_SQRT_D=inv_sqrt_d,
        num_warps=_env_int("VLLM_FL_KV_INT4_DECODE_WARPS", 8),
    )


@triton.jit
def _int4_attention_prefill_kernel(
    query_ptr,          # [num_tokens, H_q, head_size]，变长拼接布局
    key_cache_ptr,      # int8*:每页 HND 4-bit 打包数据面 + page-local scale 面
    value_cache_ptr,    # int8* 同上
    block_table_ptr,    # int32* [num_seqs, max_blocks_per_seq]
    seq_lens_ptr,       # int32* [num_seqs]
    query_start_loc_ptr,  # int32* [num_seqs + 1]，cu_seqlens_q
    output_ptr,         # [num_tokens, H_q, head_size]
    softmax_scale,      # float32
    num_seqs,           # 运行期标量（二分查找的上界）
    NUM_BLOCKS_TOTAL,   # 缓存块总数（运行时标量！大值 constexpr 特化会触发
                        # 平台 Triton 编译 bug——真机实测读路径输出全错）
    head_size: tl.constexpr,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BPB,                # block_table 每行长度（运行时标量，同上原因）
    BLOCK: tl.constexpr,     # 缓存 block_size
    TILE: tl.constexpr,      # KV tile 大小（token 数），2 的幂
    BLOCK_Q: tl.constexpr,   # 一个 q_block 覆盖的 query 位置数
    BLOCK_M: tl.constexpr,   # Q tile 行数 = BLOCK_Q * num_queries_per_kv
    BLOCK_D: tl.constexpr,   # >= head_size 的 2 次幂
    G: tl.constexpr,         # 分组数 = head_size // GROUP_SIZE
    GROUP_SIZE: tl.constexpr,
    ROTATE: tl.constexpr,    # Hadamard 旋转开关（与写路径同裁决）
    LOG2_D: tl.constexpr,    # 蝶形 stage 数（ROTATE=0 时未使用）
    INV_SQRT_D: tl.constexpr,  # 1/√D（ROTATE=0 时未使用）
):
    """int4 prefill(已验证构型)。

    差异仅三处:K/V 数据半宽加载(4-bit 打包字节)+ nibble unpack +
    反量化 q*scale+min。q_block 分块/二分查找 seq/packed GQA/causal
    tile 剪枝/赐福 dot/online softmax/epilogue 全部沿用已验证构型。
    无热窗、无 DBG、无 V_BF16、无 K_OFF(YAGNI:官方路径子集)。
    """
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    # ---- 二分查找：全局 q_block 下标 → 属于第几条 seq ----
    left = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_loc_ptr + mid)
        if val // BLOCK_Q + mid <= q_block_global_idx:
            left = mid + 1
        else:
            right = mid
    seq_idx = left - 1

    q_block_start = tl.load(query_start_loc_ptr + seq_idx) // BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start

    query_start = tl.load(query_start_loc_ptr + seq_idx)
    query_stop = tl.load(query_start_loc_ptr + seq_idx + 1)
    query_len = query_stop - query_start

    if q_block_local_idx * BLOCK_Q >= query_len:
        return

    # ---- Q 加载：packed-GQA ----
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_head = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv

    query_offset = (
        (query_start + query_pos)[:, None] * (H_q * head_size)
        + query_head[:, None] * head_size
        + offs_d[None, :]
    )
    d_mask = offs_d < head_size
    q_pos_mask = (query_pos < query_len)[:, None]
    q = tl.load(
        query_ptr + query_offset,
        mask=d_mask[None, :] & q_pos_mask,
        other=0.0,
    )  # [BLOCK_M, BLOCK_D]，原生 dtype（bf16/fp16）

    if ROTATE:
        q = _hadamard_rotate(q, BLOCK_M, BLOCK_D, LOG2_D, INV_SQRT_D).to(
            q.dtype
        )

    # ---- 循环准备：causal 剪枝 + 状态 ----
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    context_len = seq_len - query_len

    max_seq_prefix_len = context_len + q_block_local_idx * BLOCK_Q + BLOCK_Q
    max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
    num_tiles = tl.cdiv(max_seq_prefix_len, TILE)

    offs_t = tl.arange(0, TILE)
    softmax_scale_log2 = softmax_scale * 1.4426950408889634
    PAGE_BYTES: tl.constexpr = BLOCK * H_kv * (head_size // 2 + G * 8)
    PAGE_DATA_BYTES: tl.constexpr = BLOCK * H_kv * (head_size // 2)
    d2_offs = tl.arange(0, BLOCK_D // 2)
    d2_mask = d2_offs < head_size // 2
    sb_offs = tl.arange(0, 4)
    g_offs = tl.arange(0, G)

    M = tl.full([BLOCK_M], float("-inf"), tl.float32)
    L = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    for j in range(num_tiles):
        seq_offset = j * TILE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block = tl.load(
            block_table_ptr + seq_idx * BPB + seq_offset // BLOCK,
            mask=tile_mask,
            other=0,
        ).to(tl.int64)
        physical_block = tl.maximum(physical_block, 0)

        page_base = physical_block * PAGE_BYTES
        row_base = (
            page_base + kv_head_idx * (BLOCK * (head_size // 2))
            + (seq_offset % BLOCK) * (head_size // 2)
        )

        # ---- K tile:int4 打包字节 [BLOCK_D//2, TILE] + unpack ----
        k_bytes = tl.load(
            tl.max_contiguous(
                tl.multiple_of(
                    key_cache_ptr + row_base[None, :] + d2_offs[:, None],
                    [1, head_size // 2],
                ),
                [head_size // 2, 1],
            ),
            mask=tile_mask[None, :] & d2_mask[:, None],
            other=0,
        )
        k_q = tl.reshape(
            tl.trans(
                tl.join(
                    k_bytes.to(tl.int32) & 0x0F,
                    (k_bytes.to(tl.int32) >> 4) & 0x0F,
                ),
                (0, 2, 1),
            ),
            (BLOCK_D, TILE),
        ).to(tl.float32)
        # scale/min:每行 G*8 字节 = scale[G] + min[G](2D 拉平
        # 字节装配,平台对 3D 广播地址 + 大运行时偏移组合有前科)
        k_row2 = (
            kv_head_idx * BLOCK + (seq_offset % BLOCK)[:, None]
        ) * (G * 8)  # [TILE, 1]
        k_sbase = (
            page_base[:, None] + PAGE_DATA_BYTES + k_row2
            + g_offs[None, :] * 4
        )  # [TILE, G]
        _sm = tl.reshape(
            tile_mask[:, None] & (g_offs[None, :] >= 0), (TILE * G,)
        )
        k_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        key_cache_ptr
                        + tl.reshape(k_sbase, (TILE * G,))[:, None]
                        + sb_offs[None, :],
                        [4, 1],
                    ),
                    [G, 4],
                ),
                mask=_sm[:, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF  # [TILE*G, 4]
        k_scale = tl.reshape(
            tl.sum(k_bytes << (sb_offs[None, :] * 8), axis=1).to(
                tl.float32, bitcast=True
            ),
            (TILE, G),
        )
        kmin_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        key_cache_ptr
                        + tl.reshape(k_sbase + G * 4, (TILE * G,))[:, None]
                        + sb_offs[None, :],
                        [4, 1],
                    ),
                    [G, 4],
                ),
                mask=_sm[:, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF  # [TILE*G, 4]
        k_min = tl.reshape(
            tl.sum(kmin_bytes << (sb_offs[None, :] * 8), axis=1).to(
                tl.float32, bitcast=True
            ),
            (TILE, G),
        )
        # 非对称反量化：deq = q * scale + min（转置布局下
        # reshape (G, GROUP_SIZE, TILE)，scale 转置成 [G, TILE]）
        k_scale_t = tl.trans(k_scale)  # [G, TILE]
        k_min_t = tl.trans(k_min)      # [G, TILE]
        k = (
            tl.reshape(k_q, (G, GROUP_SIZE, TILE))
            * k_scale_t[:, None, :]
            + k_min_t[:, None, :]
        ).to(q.dtype)
        k = tl.reshape(k, (BLOCK_D, TILE))

        # ---- scores + causal mask ----
        S = tl.dot(q, k) * softmax_scale_log2

        query_abs_pos = context_len + query_pos[:, None]   # [BLOCK_M, 1]
        seq_mask = seq_offset[None, :] <= query_abs_pos    # [BLOCK_M, TILE]
        S = tl.where(q_pos_mask & seq_mask, S, float("-inf"))

        # ---- online softmax ----
        m_j = tl.maximum(M, tl.max(S, axis=1))
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        P = tl.exp2(S - m_j[:, None])         # [BLOCK_M, TILE]
        l_j = tl.sum(P, axis=1)               # [BLOCK_M]
        alpha = tl.where(j > 0, tl.exp2(M - m_j), 0.0)  # [BLOCK_M]
        acc = acc * alpha[:, None]
        L = L * alpha + l_j
        M = m_j

        # ---- V tile:int4 打包字节 [TILE, BLOCK_D//2] + unpack ----
        v_bytes = tl.load(
            tl.max_contiguous(
                tl.multiple_of(
                    value_cache_ptr + row_base[:, None] + d2_offs[None, :],
                    [head_size // 2, 1],
                ),
                [1, head_size // 2],
            ),
            mask=tile_mask[:, None] & d2_mask[None, :],
            other=0,
        )
        v_q = tl.reshape(
            tl.join(
                v_bytes.to(tl.int32) & 0x0F, (v_bytes.to(tl.int32) >> 4) & 0x0F
            ),
            (TILE, BLOCK_D),
        ).to(tl.float32)
        v_row = (
            kv_head_idx * BLOCK + (seq_offset % BLOCK)[:, None, None]
        ) * (G * 8)
        v_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        value_cache_ptr + page_base[:, None, None]
                        + PAGE_DATA_BYTES + v_row
                        + g_offs[None, :, None] * 4
                        + sb_offs[None, None, :],
                        [16, 4, 1],
                    ),
                    [1, G, 4],
                ),
                mask=tile_mask[:, None, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF
        v_scale = tl.sum(v_bytes << (sb_offs[None, None, :] * 8), axis=2).to(
            tl.float32, bitcast=True
        )  # [TILE, G]
        vmin_bytes = (
            tl.load(
                tl.max_contiguous(
                    tl.multiple_of(
                        value_cache_ptr + page_base[:, None, None]
                        + PAGE_DATA_BYTES + v_row + G * 4
                        + g_offs[None, :, None] * 4
                        + sb_offs[None, None, :],
                        [16, 4, 1],
                    ),
                    [1, G, 4],
                ),
                mask=tile_mask[:, None, None],
                other=0,
            ).to(tl.int32)
        ) & 0xFF
        v_min = tl.sum(vmin_bytes << (sb_offs[None, None, :] * 8), axis=2).to(
            tl.float32, bitcast=True
        )  # [TILE, G]
        v = (
            tl.reshape(v_q, (TILE, G, GROUP_SIZE))
            * v_scale[:, :, None]
            + v_min[:, :, None]
        ).to(q.dtype)
        v = tl.reshape(v, (TILE, BLOCK_D))

        acc += tl.dot(P.to(q.dtype), v)

    # ---- epilogue：acc / L 写回 ----
    L_inv = 1.0 / L
    L_inv = L_inv * (2.0 - L * L_inv)
    L_inv = L_inv * (2.0 - L * L_inv)
    L_inv = L_inv * (2.0 - L * L_inv)
    out = acc * L_inv[:, None]  # [BLOCK_M, BLOCK_D]
    if ROTATE:
        out = _hadamard_rotate(out, BLOCK_M, BLOCK_D, LOG2_D, INV_SQRT_D)
    out_offset = (
        (query_start + query_pos)[:, None] * (H_q * head_size)
        + query_head[:, None] * head_size
        + offs_d[None, :]
    )
    tl.store(
        output_ptr + out_offset,
        out,
        mask=d_mask[None, :] & q_pos_mask,
    )


def int4_attention_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    output: torch.Tensor,
    softmax_scale: float,
) -> None:
    """int4 prefill / chunked prefill / 混合步注意力(unified 2d 结构)。

    骨架:q_block 分块 + 二分查找 seq +
    packed GQA + causal tile 剪枝 + kernel 内反量化。无热窗/无 DBG/
    无 V_BF16(YAGNI)。

    Args:
        query: [num_tokens, num_heads, head_size]，变长拼接布局。
        key_cache/value_cache: int8，分配形状 [num_blocks, block_size,
                                num_kv_heads, padded](padded = head_size//2
                                + G*2*SCALE_BYTES);每页内含紧凑 HND 4-bit
                                打包数据面和 page-local scale 面。
        block_table: [num_seqs, max_blocks_per_seq] int32。
        seq_lens: [num_seqs] int32，含本步 token（context + query）。
        query_start_loc: [num_seqs + 1] int32，cu_seqlens_q。
        output: [num_tokens, num_heads, head_size]，与 query 同 dtype。

    约束：causal=True；grid 用上界（零同步），多余的 program 在 kernel 内早退。
    """
    num_tokens, H_q, head_size = query.shape
    _, BLOCK, H_kv, padded = key_cache.shape
    G = head_size // GROUP_SIZE
    assert head_size % GROUP_SIZE == 0, (
        f"KV int4 requires head_size divisible by {GROUP_SIZE}, "
        f"got {head_size}"
    )
    assert padded == head_size // 2 + G * 2 * SCALE_BYTES
    assert output.shape == query.shape
    num_seqs = seq_lens.shape[0]
    if num_tokens == 0:
        return

    num_queries_per_kv = H_q // H_kv
    BLOCK_M = _env_int("VLLM_FL_KV_INT4_BLOCK_M", 256)
    if BLOCK_M < 16 or BLOCK_M % num_queries_per_kv != 0:
        BLOCK_M = (
            64
            if num_queries_per_kv <= 64
            else triton.next_power_of_2(num_queries_per_kv)
        )
    BLOCK_Q = BLOCK_M // num_queries_per_kv
    TILE = _env_int("VLLM_FL_KV_INT4_TILE", 128)
    BLOCK_D = triton.next_power_of_2(head_size)
    _require_pow2("cache block_size", BLOCK)
    _require_pow2("head_size // GROUP_SIZE", head_size // GROUP_SIZE)
    _require_pow2("TILE (VLLM_FL_KV_INT4_TILE)", TILE)
    _require_pow2("BLOCK_M (VLLM_FL_KV_INT4_BLOCK_M)", BLOCK_M)
    _require_pow2("head_size", head_size)
    _require_pow2("num_queries_per_kv (H_q//H_kv)", num_queries_per_kv)

    rotate = rotation_enabled(head_size)
    log2_d = head_size.bit_length() - 1 if rotate else 0
    inv_sqrt_d = 1.0 / math.sqrt(head_size) if rotate else 1.0

    total_num_q_blocks = num_tokens // BLOCK_Q + num_seqs

    _int4_attention_prefill_kernel[(total_num_q_blocks, H_kv)](
        query,
        key_cache,
        value_cache,
        block_table.to(torch.int32),
        seq_lens.to(torch.int32),
        query_start_loc.to(torch.int32),
        output,
        softmax_scale,
        num_seqs,
        NUM_BLOCKS_TOTAL=key_cache.shape[0],
        head_size=head_size,
        H_q=H_q,
        H_kv=H_kv,
        num_queries_per_kv=num_queries_per_kv,
        BPB=block_table.shape[1],
        BLOCK=BLOCK,
        TILE=TILE,
        BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M,
        BLOCK_D=BLOCK_D,
        G=G,
        GROUP_SIZE=GROUP_SIZE,
        ROTATE=rotate,
        LOG2_D=log2_d,
        INV_SQRT_D=inv_sqrt_d,
        num_warps=_env_int("VLLM_FL_KV_INT4_PREFILL_WARPS", 16),
    )
