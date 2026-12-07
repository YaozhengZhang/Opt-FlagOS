# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""沐曦快速采样过滤(VLLM_FL_FAST_SAMPLER=1,默认关,只沐曦生效)。

4K 全场 profiler(2026-10-18,4241 步)实测:采样链 52ms/步 = 沐曦 torch fork
的 aten::sort 一个 op——sort 本体 24.9ms + compute_global_hist_kernel 10.5ms
+ sweep 14.2ms(表内 1:1:8 完美对齐、无 multinomial 行;hist/sweep 是沐曦
直方图基数排序的私有内核,不是 flashinfer/采样内核)。采样路由本就是
forward_native(裸查证实),无 flashinfer 参与。

本补丁一条手术:apply_top_k_top_p -> topk(4096) 截断版过滤,与官方
apply_top_k_top_p_pytorch(vllm 0.24,沐曦 serve 的参考语义)逐位一致:
  - top-k = 值阈值:第 k 大值及以上全保(平局保全部);
  - 先 -inf 掩码再 softmax(分母 = 保集 exp 和;纯 top-p 时 = 全词表分母);
  - top-p = 严格前缀:保 cum_prev < p(无跨界补偿 token)。
截断域外一律 -inf;平分布行的截断偏差(官方保 ~pV 个,本实现保 cap 个)
仅退化输入有差,已接受。benm 实测只设 top_p=0.95(k=None,表内无 gather/lt
且 masked_fill_ 1/步),本实现走纯 top-p 分支。

配套 serve env(必须,缺了 topk 被 flag_gems 拦截会 pri_mem 崩):
  VLLM_FL_FLAGOS_BLACKLIST_APPEND=topk —— flag_gems 在 serve 里全量
  拦截 dispatcher,其 triton topk(k=4096)每线程局部内存 ~20KB 超驱动
  4KB 上限;黑名单让 topk 走原生内核(serve 实测 405us/步)。

实测教训(2026-10-18,40 步窗口):
  - 本实现每步内核数必须控制在 ~20 个级(官方同款)。初版踩了三颗
    沐曦 torch fork 内核风暴(full_like 内 9000 内核、max 366 内核、
    高级索引 4550 内核/步):裸测全快(0.13/0.51/0.82ms),serve 里
    torch.profiler 开着时每个事件 ~30us 记录开销 → 400ms+/步纯开销,
    沐曦 kineto 的 CUDA 计时还被 CPU 排队污染(小内核显示 65x"变慢")。
    修法:max 用 topk 首列、full_like 拆 empty+fill、高级索引换 scatter_。
  - 性能实测需在无 profiler 的 serve 里拿吞吐数(profiler 只用于短窗
    口诊断,勿与吞吐验收混跑)。
"""

import os

import torch

_TOPP_CAP = 4096


def _apply_top_k_top_p_fast(logits, k, p):
    """topk 截断版 top-k/top-p 过滤,输出契约与官方一致(-inf 掩码)。"""
    import vllm.v1.sample.ops.topk_topp_sampler as tks

    if p is None and k is None:
        return logits
    if logits.dtype != torch.float32:
        # 非 fp32 罕见路径:回官方实现保语义
        return tks.apply_top_k_top_p_pytorch(logits, k, p)
    if not logits.is_contiguous():
        # serving 的 logits 是 logits_processor 切片出的非连续视图
        logits = logits.contiguous()
    B, V = logits.shape
    cap = min(_TOPP_CAP, V)
    if k is not None and (k > cap).any().item():
        # k 超过截断宽度的罕见路径:回官方实现保语义
        return tks.apply_top_k_top_p_pytorch(logits, k, p)

    vals, idx = torch.topk(logits, cap, dim=-1, sorted=True)  # 降序

    if k is not None:
        # 官方 top-k = 值阈值:第 k 大值及以上全保(平局保全部);k<=0 哨兵行全保
        ki = k.clamp(min=1, max=cap) - 1
        thr = vals.gather(1, ki[:, None])
        kept_k = (vals >= thr) | (k[:, None] <= 0)
    else:
        kept_k = torch.ones(B, cap, dtype=torch.bool, device=logits.device)

    if p is not None:
        # topk 首列即行最大值,免全词表 max(沐曦 max 被拆成 366 个小内核,
        # serve+profiler 下放大到 152ms/次;裸测仅 0.51ms)
        m = vals[:, :1]
        e_all_sum = (logits - m).exp().sum(dim=-1)  # 全词表分母
        e = (vals - m).exp()
        if k is not None:
            # 官方先 -inf 掩码再 softmax → 分母 = 保集 exp 和
            e = e.where(kept_k, torch.zeros_like(e))
            denom = e.sum(dim=-1)
            denom = torch.where(k <= 0, e_all_sum, denom)
        else:
            denom = e_all_sum
        probs = e / denom[:, None]
        cum_prev = probs.cumsum(dim=-1) - probs
        # 官方掩码:cum_prev >= p 掩掉;第 1 名 cum_prev=0 永保
        mask = cum_prev < p[:, None]
    else:
        mask = torch.ones(B, cap, dtype=torch.bool, device=logits.device)

    mask &= kept_k

    # 输出:empty+fill(-inf)+scatter_,避免两个沐曦内核风暴:
    #  - torch.full_like 内部 = zero_+full 拆成 ~9000 个小内核(732ms/次);
    #  - 高级索引 get ~4550 个小内核/步(393ms/步);
    # 裸测:fill_ 0.04ms、scatter_ 1.12ms,同为官方老表验证过的 op。
    out = torch.empty_like(logits)
    out.fill_(float("-inf"))
    src = vals.masked_fill(~mask, float("-inf"))
    out.scatter_(dim=-1, index=idx, src=src)
    return out


def _install() -> bool:
    mode = os.environ.get("VLLM_FL_FAST_SAMPLER")
    if mode != "1":
        return False
    import vllm.v1.sample.ops.topk_topp_sampler as tks

    # 过滤换 topk(4096) 截断版(覆盖现有补丁的 pytorch 全排序回退)
    tks.apply_top_k_top_p = _apply_top_k_top_p_fast

    if "topk" not in os.environ.get("VLLM_FL_FLAGOS_BLACKLIST_APPEND", ""):
        print(
            "[fast-sampler] WARN VLLM_FL_FLAGOS_BLACKLIST_APPEND 缺 topk:"
            "serve 里 torch.topk 可能被 flag_gems 拦截(pri_mem 崩)",
            flush=True,
        )
    print("[fast-sampler] 已安装:topk(4096) 截断过滤", flush=True)
    return True


_install()
