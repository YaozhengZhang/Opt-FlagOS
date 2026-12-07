from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

SCALE_BYTES = 4
# 4-bit 固定 group=64(设计定案,非对称):G = head_size/64 = 2。
# 无 env 面——4-bit 的 scale 开销占比翻倍,group 必须钉死才保 1.8× 容量。
GROUP_SIZE = 64


def padded_head_bytes(head_size: int) -> int:
    """int4 的 padded 行宽(字节):数据面 head_size//2(4-bit 打包)+
    尾部 scale/min 面 (head_size//GROUP_SIZE)*2*SCALE_BYTES。

    与 kernel 的断言 `padded == head_size//2 + G*2*SCALE_BYTES` 同源:
    model_runner 用它把 spec.head_size 膨胀成实际行宽(GROUP_SIZE 不整除
    时报错,而不是静默少分配导致越界写)。
    """
    assert head_size % GROUP_SIZE == 0, (
        f"KV int4 需要 head_size 能被 GROUP_SIZE({GROUP_SIZE}) 整除,"
        f"got head_size={head_size}"
    )
    return head_size // 2 + (head_size // GROUP_SIZE) * 2 * SCALE_BYTES


def _env_int(name: str, default: int) -> int:
    """真机参数扫描用：环境变量覆盖，无需改代码。"""
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


# Hadamard 旋转开关(读写两侧同结论)。4-bit 表示范围只有 15 级,
# 旋转打散异常值是精度前提——旋转路径是 int4 的唯一路径。
ROTATE = _env_int("VLLM_FL_KV_INT4_ROTATE", 1) == 1

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def rotation_enabled(head_size: int) -> bool:
    """该 head_size 是否启用 Hadamard 旋转(写/读路径的唯一裁决点)。

    读写两侧必须用同一个结论,否则缓存里的数据和读时的假设对不上。
    """
    return ROTATE and (head_size & (head_size - 1)) == 0


def get_hadamard_matrix(
    head_size: int, device: torch.device | str, dtype: torch.dtype
) -> torch.Tensor:
    """Sylvester 构造的归一化 Hadamard 矩阵 [D, D]（±1/√D，正交对称）。

    仅用于离线参考/自校验；serving kernel 用等价的蝶形变换
    （_hadamard_rotate），不加载矩阵。Hᵀ = H（对称），读写两侧同款。
    """
    key = (head_size, str(device), dtype)
    m = _HADAMARD_CACHE.get(key)
    if m is None:
        if head_size & (head_size - 1) != 0:
            raise ValueError(
                f"Hadamard rotation requires power-of-2 head_size, "
                f"got {head_size}"
            )
        h = torch.ones(1, 1)
        while h.shape[0] < head_size:
            h = torch.cat(
                [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0
            )
        m = (
            (h * (1.0 / math.sqrt(head_size)))
            .to(device=device, dtype=dtype)
            .contiguous()
        )
        _HADAMARD_CACHE[key] = m
    return m


@triton.jit
def _hadamard_rotate(
    x,                        # [R, BLOCK_D]，末维是通道
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOG2_D: tl.constexpr,     # log2(head_size)，蝶形 stage 数
    INV_SQRT_D: tl.constexpr,  # 1/√D，最终归一化
):
    """radix-2 无归一化 FWT 蝶形 × 1/√D ≡ x·H（H 为 Hadamard 矩阵）。

    stage m：把间隔 m 的一对通道做和/差（new[d] = x[d] ± x[d^m]）。
    全部 LOG2_D 个 stage 后得到 x·H_int（±1 矩阵），再乘 1/√D。
    全寄存器运算——不加载 [D,D] 矩阵（32KB 寄存器压力 + 每行 512B 访存），
    读路径的 q 旋转与写路径的 K/V 旋转共用此实现，保证两侧逐位一致。
    """
    xf = x.to(tl.float32)
    for i in tl.static_range(LOG2_D):
        # stage 步长 m = 2^i：直接写进形状表达式，不引入 loop-carried 的
        # Python 变量——真机实测该平台会把 static_range 里携带的非张量
        # 变量（如 m *= 2）提升成 tensor，tl.reshape 的 shape 检查只认
        # constexpr[int]，直接编译失败。通道 d = p·2m + b·m + r（r < m），
        # 伙伴 = d ^ m（b 翻转）；转置把 pair 位挪到最后供 tl.split 切两半。
        t = tl.trans(
            tl.reshape(xf, (R, BLOCK_D // (2 * (1 << i)), 2, 1 << i)),
            (0, 1, 3, 2),
        )  # [R, BLOCK_D//(2m), m, 2]
        lo, hi = tl.split(t)  # 各 [R, BLOCK_D//(2m), m]：d&m==0 与 d&m!=0
        s = tl.join(lo + hi, lo - hi)  # [R, BLOCK_D//(2m), m, 2]
        xf = tl.reshape(tl.trans(s, (0, 1, 3, 2)), (R, BLOCK_D))
    return xf * INV_SQRT_D


@triton.jit
def _round_half_to_even(x):
    """与 torch.round 语义一致（银行家舍入）。
    抄自 flaggems quantization 的同名实现，避免依赖平台 libdevice。"""
    floor = tl.floor(x)
    fraction = x - floor
    is_odd = tl.abs(floor - 2.0 * tl.floor(floor / 2.0)) > 0.5
    round_up = (fraction > 0.5) | ((tl.abs(fraction - 0.5) < 1e-10) & is_odd)
    return tl.where(round_up, floor + 1.0, floor)


@triton.jit
def _reshape_and_cache_int4_kernel(
    key_ptr,          # bf16/fp16* [T, H, D]
    value_ptr,        # 同上
    key_cache_ptr,    # int8*  每页 HND 4-bit 打包数据面 + page-local scale 面
    value_cache_ptr,  # int8*  同上
    slot_ptr,         # int64* [T]
    num_tokens,       # 运行时标量(同 NUM_BLOCKS_TOTAL 的编译 bug 规避)
    NUM_BLOCKS_TOTAL,  # 缓存块总数(运行时标量,大值 constexpr 触发平台编译 bug)
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,  # >= D 的 2 次幂
    G: tl.constexpr,        # 每行分组数 = D // GROUP_SIZE(= 2)
    GROUP_SIZE: tl.constexpr,
    LOG2_D: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
    TILE_T: tl.constexpr,   # 每 program 的 token 数(16)
):
    """4-bit 旋转版写 kernel:一个 program 管 TILE_T 个连续 token。

    旋转写 kernel(已验证构型),要点:
    量化 4-bit([0,15] 无符号)、打包 nibble(偶低奇高)、数据面行宽 D/2 字节。
    scale 面写法 = 三次修复版的逐字节平面 2D 直存。
    """
    pid = tl.program_id(0)
    tok_offs = pid * TILE_T + tl.arange(0, TILE_T)  # [TILE_T]
    t_mask = tok_offs < num_tokens
    slots = tl.load(slot_ptr + tok_offs, mask=t_mask, other=-1)  # [TILE_T]
    valid = t_mask & (slots >= 0)  # -1 槽:不量化结果也不写
    # 平台掩码访存对非法地址行为不可靠:越界 token 行 clamp 到最后一行、
    # -1 槽 clamp 到 0,让被 mask 的行全部落到合法内存
    tok_safe = tl.minimum(tok_offs, num_tokens - 1)
    slots_safe = tl.maximum(slots, 0)
    block_ids = slots_safe // BLOCK
    offsets = slots_safe % BLOCK

    PAGE_BYTES: tl.constexpr = BLOCK * H * (D // 2 + G * 8)
    PAGE_DATA_BYTES: tl.constexpr = BLOCK * H * (D // 2)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    d2_offs = tl.arange(0, BLOCK_D // 2)
    d2_mask = d2_offs < D // 2
    sb_offs = tl.arange(0, 4)
    g_offs = tl.arange(0, G)

    for h in tl.static_range(H):
        head_base = h * (BLOCK * (D // 2))

        k = tl.load(
            key_ptr + tok_safe[:, None] * (H * D) + h * D + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        )  # [TILE_T, BLOCK_D] native dtype
        k_rot = _hadamard_rotate(k, TILE_T, BLOCK_D, LOG2_D, INV_SQRT_D)
        k_g = tl.reshape(k_rot, (TILE_T, G, GROUP_SIZE))
        k_min = tl.min(k_g, axis=2)  # [TILE_T, G]
        k_max = tl.max(k_g, axis=2)  # [TILE_T, G]
        # scale = (max-min)/15:平台 fast 除法不准 → 乘编译期常量 1/15
        k_scale = (k_max - k_min) * 0.06666666666666667
        k_scale = tl.where(k_scale != 0.0, k_scale, 1.0)  # 常值组防除零
        k_q = tl.div_rn(k_g - k_min[:, :, None], k_scale[:, :, None])
        k_q = tl.minimum(tl.maximum(k_q, 0.0), 15.0)
        k_q = _round_half_to_even(k_q).to(tl.int8)  # [TILE_T, G, GROUP_SIZE]
        k_q = tl.reshape(k_q, (TILE_T, BLOCK_D))
        # 打包:偶元素(2c)低 nibble、奇元素(2c+1)高 nibble(int32 位运算,
        # 平台 int8 位运算未验证)
        k_lo, k_hi = tl.split(tl.reshape(k_q, (TILE_T, BLOCK_D // 2, 2)))
        k_pack = (
            (k_lo.to(tl.int32) & 0x0F) | ((k_hi.to(tl.int32) & 0x0F) << 4)
        ).to(tl.int8)  # [TILE_T, BLOCK_D//2]
        tl.store(
            key_cache_ptr + block_ids[:, None] * PAGE_BYTES + head_base
            + offsets[:, None] * (D // 2) + d2_offs[None, :],
            k_pack,
            mask=valid[:, None] & d2_mask[None, :],
        )
        # scale 面:每行 G*8 字节 = scale[G] + min[G](三次修复写法)
        k32 = k_scale.to(tl.int32, bitcast=True)   # [TILE_T, G]
        km32 = k_min.to(tl.int32, bitcast=True)    # [TILE_T, G]
        krow_bytes = (
            block_ids * PAGE_BYTES + PAGE_DATA_BYTES
            + (h * BLOCK + offsets) * (G * 8)
        )  # [TILE_T] 行基址(字节)
        m2d = valid[:, None] & (g_offs[None, :] >= 0)  # [TILE_T, G] 全 2D
        for b in tl.static_range(4):
            gb = ((k32 >> (b * 8)) & 0xFF).to(tl.int8)  # [TILE_T, G]
            tl.store(
                key_cache_ptr + krow_bytes[:, None] + g_offs[None, :] * 4 + b,
                gb,
                mask=m2d,
            )
            mb = ((km32 >> (b * 8)) & 0xFF).to(tl.int8)  # [TILE_T, G]
            tl.store(
                key_cache_ptr + krow_bytes[:, None] + g_offs[None, :] * 4 + G * 4 + b,
                mb,
                mask=m2d,
            )

        v = tl.load(
            value_ptr + tok_safe[:, None] * (H * D) + h * D + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        v_rot = _hadamard_rotate(v, TILE_T, BLOCK_D, LOG2_D, INV_SQRT_D)
        v_g = tl.reshape(v_rot, (TILE_T, G, GROUP_SIZE))
        v_min = tl.min(v_g, axis=2)
        v_max = tl.max(v_g, axis=2)
        v_scale = (v_max - v_min) * 0.06666666666666667
        v_scale = tl.where(v_scale != 0.0, v_scale, 1.0)
        v_q = tl.div_rn(v_g - v_min[:, :, None], v_scale[:, :, None])
        v_q = tl.minimum(tl.maximum(v_q, 0.0), 15.0)
        v_q = _round_half_to_even(v_q).to(tl.int8)
        v_q = tl.reshape(v_q, (TILE_T, BLOCK_D))
        v_lo, v_hi = tl.split(tl.reshape(v_q, (TILE_T, BLOCK_D // 2, 2)))
        v_pack = (
            (v_lo.to(tl.int32) & 0x0F) | ((v_hi.to(tl.int32) & 0x0F) << 4)
        ).to(tl.int8)
        tl.store(
            value_cache_ptr + block_ids[:, None] * PAGE_BYTES + head_base
            + offsets[:, None] * (D // 2) + d2_offs[None, :],
            v_pack,
            mask=valid[:, None] & d2_mask[None, :],
        )
        v32 = v_scale.to(tl.int32, bitcast=True)
        vm32 = v_min.to(tl.int32, bitcast=True)
        vrow_bytes = (
            block_ids * PAGE_BYTES + PAGE_DATA_BYTES
            + (h * BLOCK + offsets) * (G * 8)
        )
        for b in tl.static_range(4):
            gb = ((v32 >> (b * 8)) & 0xFF).to(tl.int8)
            tl.store(
                value_cache_ptr + vrow_bytes[:, None] + g_offs[None, :] * 4 + b,
                gb,
                mask=m2d,
            )
            mb = ((vm32 >> (b * 8)) & 0xFF).to(tl.int8)
            tl.store(
                value_cache_ptr + vrow_bytes[:, None] + g_offs[None, :] * 4 + G * 4 + b,
                mb,
                mask=m2d,
            )


def reshape_and_cache_int4(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """4-bit 量化 K/V 并按 slot_mapping 写入缓存(量化已融合进 kernel)。

    布局:每页 HND 4-bit 打包数据面 [H, BLOCK, D//2 字节] + page-local
    scale 面 [H, BLOCK, G](scale+min 各 fp32,小端)。仅旋转路径(4-bit
    表示范围只有 15 级,旋转打散异常值是精度前提;ROTATE=0 直接报错)。

    Args:
        key/value: [num_tokens, num_kv_heads, head_size] 浮点(fp16/bf16)。
        key_cache/value_cache: int8,分配形状 [num_blocks, block_size,
                                num_kv_heads, padded](padded = head_size//2
                                + G*2*SCALE_BYTES);每页数据后跟本页 scale。
        slot_mapping: [num_tokens] int64;-1 的槽位被跳过(融合后这些
                      token 连量化都不做)。
    """
    num_tokens, H, D = key.shape
    num_blocks, BLOCK, _, padded = key_cache.shape
    G = D // GROUP_SIZE
    assert D % GROUP_SIZE == 0, "分组量化要求 head_size 是 GROUP_SIZE 的倍数"
    # 量化/反量化 reshape 都要求 BLOCK_D == head_size,非 2 次幂 head_size
    # 会在编译期炸;读写两侧一起拦
    assert D & (D - 1) == 0, f"KV int4 需要 head_size 为 2 的幂,got {D}"
    assert padded == D // 2 + G * 2 * SCALE_BYTES, (
        f"cache tail mismatch: padded={padded}, head_size={D}, "
        f"组数 G={G}(每组 scale+min 共 {2*SCALE_BYTES} 字节)"
    )
    assert rotation_enabled(D), (
        "KV int4 仅支持旋转路径(ROTATE=1 且 head_size 为 2 的幂)"
    )
    if num_tokens == 0:
        return
    BLOCK_D = triton.next_power_of_2(D)
    _reshape_and_cache_int4_kernel[(triton.cdiv(num_tokens, 16),)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping.to(torch.int64),
        num_tokens,
        NUM_BLOCKS_TOTAL=num_blocks,
        H=H,
        D=D,
        BLOCK=BLOCK,
        BLOCK_D=BLOCK_D,
        G=G,
        GROUP_SIZE=GROUP_SIZE,
        LOG2_D=D.bit_length() - 1,
        INV_SQRT_D=1.0 / math.sqrt(D),
        TILE_T=16,
        num_warps=2,
    )
