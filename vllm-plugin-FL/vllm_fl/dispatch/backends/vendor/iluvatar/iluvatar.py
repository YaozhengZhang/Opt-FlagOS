# Copyright (c) 2026 BAAI. All rights reserved.

"""
ILUVATAR backend implementation.

This backend provides operator implementations for Iluvatar GPUs.
Iluvatar uses a CUDA-compatible architecture.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import torch

from vllm_fl.dispatch.backends.base import Backend

logger = logging.getLogger(__name__)


def patch_triton_language_for_iluvatar() -> None:
    """Add make_tensor_descriptor stub to triton.language for triton < 3.3.

    triton JIT's DependencyFinder walks all @triton.jit function bodies at
    cache_key computation time (first compile, not import). Even dead-code
    branches guarded by ``USE_TD: tl.constexpr = False`` cause AttributeError
    when ``tl.make_tensor_descriptor`` does not exist, because DependencyFinder
    resolves ``tl.*`` attributes to compute a stable kernel hash.

    The _Stub below is a plain Python callable + hashable object that satisfies
    attribute lookup. It raises at call-time so accidental USE_TD=True usage is
    caught immediately.

    TODO: Remove once minimum supported triton version is >= 3.3.
    """
    try:
        import triton.language as tl

        if hasattr(tl, "make_tensor_descriptor"):
            return  # triton >= 3.3, nothing to do

        class _TensorDescriptorStub:
            """Stub for tl.make_tensor_descriptor — callable and hashable."""

            def __call__(self, *args, **kwargs):
                raise RuntimeError(
                    "tl.make_tensor_descriptor is not available on triton < 3.3. "
                    "Ensure VLLM_TRITON_ATTN_USE_TD=0 (the default on iluvatar)."
                )

            def __hash__(self):
                return hash("_tl_make_tensor_descriptor_stub")

            def __repr__(self):
                return "<tl.make_tensor_descriptor stub for triton<3.3>"

        tl.make_tensor_descriptor = _TensorDescriptorStub()
        logger.info(
            "Patched triton.language: added make_tensor_descriptor stub "
            "(triton < 3.3 detected; USE_TD=False assumed on iluvatar)."
        )
    except Exception as e:
        logger.warning("Failed to patch triton.language for iluvatar: %s", e)


def patch_triton_chained_or_for_iluvatar() -> None:
    """Rewrite chained boolean 'or' chains in vllm triton kernels.

    Iluvatar's triton version (3.2.x) raises UnsupportedLanguageConstruct for
    chained boolean operators like ``A or B or C`` inside @triton.jit functions.
    Rewrites the affected source file in-place (idempotent).

    Must be called from the main process BEFORE Worker subprocesses start,
    so the patched file is on disk when Workers import the module.

    Applies only when triton < 3.3 — later versions support chained boolean
    operators natively.

    TODO: Remove once minimum supported Iluvatar triton version is >= 3.3.
    """
    import re
    import importlib.util
    import pathlib
    import sys

    # Only needed for triton < 3.3.
    try:
        import triton as _triton
        _tv = tuple(int(x) for x in _triton.__version__.split(".")[:2])
        if _tv >= (3, 3):
            return
    except Exception as e:
        logger.warning(
            "patch_triton_chained_or_for_iluvatar: cannot determine triton version, "
            "applying patch defensively: %s", e
        )

    _MARKER = "# _iluvatar_chained_or_patched"

    spec = importlib.util.find_spec("vllm.v1.attention.ops.triton_attention_helpers")
    if spec is None or spec.origin is None:
        logger.warning(
            "patch_triton_chained_or_for_iluvatar: "
            "vllm.v1.attention.ops.triton_attention_helpers not found, skipping."
        )
        return

    fpath = pathlib.Path(spec.origin)
    try:
        src = fpath.read_text()
    except Exception as e:
        logger.warning("patch_triton_chained_or_for_iluvatar: cannot read %s: %s", fpath, e)
        return

    if _MARKER in src:
        return  # already patched

    # Replace: A or B or C  →  (A or B) or C
    _OPERAND = r'(?:not\s+)?(?:\([^)]*\)|\w+)'
    pattern = re.compile(
        r'(' + _OPERAND + r')\s+or\s+(' + _OPERAND + r')\s+or\s+(' + _OPERAND + r')'
    )

    def _rewrite(m: re.Match) -> str:
        return f"({m.group(1)} or {m.group(2)}) or {m.group(3)}"

    new_src, count = re.subn(pattern, _rewrite, src)
    if count == 0:
        return  # nothing to patch

    new_src += f"\n{_MARKER}\n"
    try:
        fpath.write_text(new_src)
    except Exception as e:
        logger.warning(
            "patch_triton_chained_or_for_iluvatar: cannot write %s: %s", fpath, e
        )
        return

    # Clear pycache so Python and triton both see the patched source.
    pycache = fpath.parent / "__pycache__"
    if pycache.exists():
        import shutil
        try:
            shutil.rmtree(pycache)
        except Exception:
            pass  # non-fatal

    # Evict from sys.modules so this process reimports the patched source.
    sys.modules.pop("vllm.v1.attention.ops.triton_attention_helpers", None)

    logger.info(
        "patch_triton_chained_or_for_iluvatar: rewrote %d chained-or expression(s) in %s",
        count, fpath,
    )


def patch_triton_perf_model_for_iluvatar() -> None:
    """
    Patch triton.ops.matmul_perf_model.get_clock_rate_in_khz for iluvatar.

    On iluvatar, neither `ixsmi` nor `libnvidia-ml.so` is available, so the
    default implementation crashes. We replace it with a fixed value that
    matches typical iluvatar BI-V150 SM clock (1500 MHz = 1500000 kHz).

    The function is decorated with @functools.lru_cache so assigning a new
    callable to the module attribute is sufficient — callers import the name
    directly, so we also patch the reference in the testing helper.

    Applies only when triton < 3.3 — later versions handle missing nvsmi/nvml
    natively or remove triton.ops.matmul_perf_model entirely.

    TODO: Remove once minimum supported Iluvatar triton version is >= 3.3.
    """
    try:
        import triton as _triton
        _tv = tuple(int(x) for x in _triton.__version__.split(".")[:2])
        if _tv >= (3, 3):
            return

        import triton.ops.matmul_perf_model as _mpm

        if getattr(_mpm, '_iluvatar_clock_patched', False):
            return

        import functools

        @functools.lru_cache()
        def _iluvatar_get_clock_rate_in_khz():
            # BI-V150 SM clock ~1500 MHz; used only for perf-model heuristics.
            return 1500 * 1e3

        _mpm.get_clock_rate_in_khz = _iluvatar_get_clock_rate_in_khz
        _mpm._iluvatar_clock_patched = True
        logger.info(
            "Patched triton.ops.matmul_perf_model.get_clock_rate_in_khz "
            "for iluvatar (fixed 1500 MHz, no nvsmi/nvml available)."
        )
    except Exception as e:
        logger.warning(
            "Failed to patch triton perf model for iluvatar: %s", e
        )

patch_triton_chained_or_for_iluvatar()
patch_triton_language_for_iluvatar()
patch_triton_perf_model_for_iluvatar()


def patch_sampler_compile_for_iluvatar() -> None:
    # Disable torch.compile on vllm sampler ops for Iluvatar.
    # flagtree triton only supports Iluvatar backend, not cuda target.
    # TODO: Remove once flagtree triton supports cuda inductor target.
    try:
        import importlib
        _tts = importlib.import_module('vllm.v1.sample.ops.topk_topp_sampler')
        if not getattr(_tts, '_iluvatar_compile_patched', False):
            _orig = _tts.compiled_random_sample
            _tts.compiled_random_sample = getattr(_orig, '__wrapped__', _orig)
            _tts._iluvatar_compile_patched = True
            logger.info('patch_sampler_compile_for_iluvatar: unwrapped topk_topp_sampler.compiled_random_sample')
    except Exception as e:
        logger.warning('patch_sampler_compile_for_iluvatar (topk_topp): %s', e)
    try:
        import importlib
        _lp = importlib.import_module('vllm.v1.sample.ops.logprobs')
        if not getattr(_lp, '_iluvatar_compile_patched', False):
            _orig = _lp.batched_count_greater_than
            _lp.batched_count_greater_than = getattr(_orig, '__wrapped__', _orig)
            _lp._iluvatar_compile_patched = True
            logger.info('patch_sampler_compile_for_iluvatar: unwrapped logprobs.batched_count_greater_than')
    except Exception as e:
        logger.warning('patch_sampler_compile_for_iluvatar (logprobs): %s', e)
    # 运行时探针(VLLM_FL_TOPK_PROBE=1 才开,默认关;诊断完删除):
    # 统计 apply_top_k_top_p 的调用数与 k/p 是否为 None,并按批次打印
    # k/p 前几个值——回答「官方 bench 每步到底传了什么 k/p」。
    # 采样在 CUDA graph 外逐 step eager 执行(ixsys 里 _topk_topp_kernel
    # 独立于 Graph 25),Python 包装器能逐 step 计数;eager 区 .tolist()
    # 安全,无编译图 .item() 禁区问题。
    try:
        import importlib
        import os

        if os.environ.get("VLLM_FL_TOPK_PROBE") == "1":
            _cnt = {"n": 0, "with_k": 0, "with_p": 0}

            def _make_probe(tag, orig):
                def _probe(*args, **kwargs):
                    _cnt["n"] += 1
                    _k = args[1] if len(args) >= 2 else kwargs.get("k")
                    _p = args[2] if len(args) >= 3 else kwargs.get("p")
                    if _k is not None:
                        _cnt["with_k"] += 1
                    if _p is not None:
                        _cnt["with_p"] += 1
                    if _cnt["n"] <= 5 or _cnt["n"] % 500 == 0:
                        try:
                            _kv = _k.flatten()[:4].tolist() if _k is not None else None
                            _pv = _p.flatten()[:4].tolist() if _p is not None else None
                        except Exception:
                            _kv = _pv = "?"
                        logger.info(
                            "FL-TOPK-PROBE[%s] n=%d with_k=%d with_p=%d k[:4]=%s p[:4]=%s",
                            tag, _cnt["n"], _cnt["with_k"], _cnt["with_p"], _kv, _pv,
                        )
                    return orig(*args, **kwargs)
                return _probe

            _tts = importlib.import_module("vllm.v1.sample.ops.topk_topp_sampler")
            if not getattr(_tts, "_iluvatar_topk_probe", False):
                _tts.apply_top_k_top_p = _make_probe("ops", _tts.apply_top_k_top_p)
                _tts._iluvatar_topk_probe = True
            try:
                import vllm.v1.worker.gpu.sample.sampler as _gs

                if not getattr(_gs, "_iluvatar_topk_probe", False):
                    _gs.apply_top_k_top_p = _make_probe("gpu-sampler", _gs.apply_top_k_top_p)
                    _gs._iluvatar_topk_probe = True
            except Exception:
                pass
            try:
                import vllm.v1.worker.gpu.sample.states as _st

                if not getattr(_st.SamplingStates, "_iluvatar_topk_probe", False):
                    _orig_m = _st.SamplingStates.apply_top_k_top_p

                    def _probe_states(self, logits, expanded_idx_mapping, idx_mapping_np):
                        _cnt["n"] += 1
                        _tk, _tp = self.get_top_k_top_p(expanded_idx_mapping, idx_mapping_np)
                        if _tk is not None:
                            _cnt["with_k"] += 1
                        if _tp is not None:
                            _cnt["with_p"] += 1
                        if _cnt["n"] <= 5 or _cnt["n"] % 500 == 0:
                            try:
                                _kv = _tk.flatten()[:4].tolist() if _tk is not None else None
                                _pv = _tp.flatten()[:4].tolist() if _tp is not None else None
                            except Exception:
                                _kv = _pv = "?"
                            logger.info(
                                "FL-TOPK-PROBE[states] n=%d with_k=%d with_p=%d k[:4]=%s p[:4]=%s",
                                _cnt["n"], _cnt["with_k"], _cnt["with_p"], _kv, _pv,
                            )
                        return _orig_m(self, logits, expanded_idx_mapping, idx_mapping_np)

                    _st.SamplingStates.apply_top_k_top_p = _probe_states
                    _st.SamplingStates._iluvatar_topk_probe = True
            except Exception:
                pass
            logger.info("patch_sampler_compile_for_iluvatar: FL-TOPK-PROBE 运行时探针已挂载")
    except Exception as e:
        logger.warning("patch_sampler_compile_for_iluvatar (topk probe): %s", e)

patch_sampler_compile_for_iluvatar()


def patch_torch_inductor_for_iluvatar() -> None:
    """Patch torch._inductor GPUTarget to use the correct triton backend name.

    torch._inductor always passes device_type='cuda' to GPUTarget, but
    flagtree triton only registers an 'iluvatar' (3.6.x) or 'corex' (3.2.x)
    backend -- never 'cuda'.

    Fix: subclass GPUTarget to intercept 'cuda' and remap it to whatever
    backend name flagtree triton actually registered.

    Compatibility: safe to call when not using flagtree -- if triton
    has a 'cuda' backend or no backends at all, the patch is skipped.

    Hardware gate: Iluvatar only.
    TODO: Remove once torch._inductor or flagtree natively handles this.
    """
    try:
        import triton.backends as _tb
        _registered = list(getattr(_tb, 'backends', {}).keys())
        # If 'cuda' is already registered as a backend name, no patch needed
        if 'cuda' in _registered or not _registered:
            logger.debug('patch_torch_inductor_for_iluvatar: triton has cuda backend or no backends, skipping')
            return
        # Probe the actual target string expected by supports_target().
        # Different flagtree triton versions use different conventions:
        #   - 3.2.x: backend name 'iluvatar', supports_target checks == 'cuda'
        #   - 3.6.x: backend name 'iluvatar', supports_target checks == 'corex'
        # We must discover the correct target string at runtime.
        _target = None
        try:
            from triton.backends.compiler import GPUTarget as _GPUTarget
            # Include 'cuda' in probes — some backends accept 'cuda' as target
            for _probe in ('cuda', 'corex', 'iluvatar') + tuple(_registered):
                try:
                    _t = object.__new__(_GPUTarget)
                    _GPUTarget.__init__(_t, _probe, 90, False)
                    for _bname in _registered:
                        if _tb.backends[_bname].compiler.supports_target(_t):
                            _target = _probe
                            break
                except Exception:
                    pass
                if _target:
                    break
        except Exception:
            pass
        if not _target:
            _target = 'corex'  # safe default for all known flagtree versions

        # If the discovered target is already 'cuda', no remapping needed —
        # inductor naturally passes 'cuda' to GPUTarget.
        if _target == 'cuda':
            logger.info(
                "patch_torch_inductor_for_iluvatar: backend '%s' already "
                "supports target='cuda', no GPUTarget remap needed.",
                _registered,
            )
            return
    except Exception:
        logger.debug('patch_torch_inductor_for_iluvatar: cannot inspect triton backends, skipping')
        return

    try:
        import torch._inductor.runtime.triton_heuristics as _th
        from triton.backends.compiler import GPUTarget as _OrigGPUTarget

        if getattr(_th, '_iluvatar_gputarget_patched', False):
            return

        _remap_target = _target

        class _IluvatarGPUTarget(_OrigGPUTarget):
            """GPUTarget wrapper that remaps 'cuda' to the flagtree backend."""
            def __new__(cls, backend, *args, **kwargs):
                if backend == 'cuda':
                    backend = _remap_target
                return super().__new__(cls)

            def __init__(self, backend, *args, **kwargs):
                if backend == 'cuda':
                    backend = _remap_target
                super().__init__(backend, *args, **kwargs)

        _th.GPUTarget = _IluvatarGPUTarget
        _th._iluvatar_gputarget_patched = True
        logger.info(
            "Patched torch._inductor GPUTarget: 'cuda' -> '%s' (iluvatar)",
            _remap_target,
        )
    except Exception as e:
        logger.warning(
            "Failed to patch torch._inductor for iluvatar triton backend: %s", e
        )

patch_torch_inductor_for_iluvatar()


def patch_unquantized_gemm_for_iluvatar() -> None:
    """NaN 规避:unquantized GEMM 从 F.linear 换成切分 mm 路径。

    真机长生成时 gate_up 的 F.linear 路径间歇产出 16 列 NaN,而同一批
    数据的 torch.matmul / mm / F.linear 独立回放全部干净 —— 差异只剩
    serving 运行环境里的平台 GEMM 行为。bias 为空且 2D CUDA 输入时
    走 mm(方阵/大 N 权重切半),其余回落原实现;已三连验证,为永久
    workaround(实验开关 VLLM_FL_GEMM_PATH/SPLIT 已于 2026-10-10
    清理删除,行为硬编码)。
    """
    try:
        import vllm.model_executor.layers.utils as _u

        if getattr(_u, "_fl_gemm_patched", False):
            return
        _orig = _u.default_unquantized_gemm

        def _patched(layer, x, weight, bias=None):
            if x.dim() == 2 and x.is_cuda and bias is None:
                # 平台 GEMM 数据相关 NaN 的 workaround:切分 mm。
                # 真机实测 V_BF16 轨迹下 o_proj([3-4,2048]@[2048,2048])
                # 一轮 28 次产毒,而 qkv/gate_up/down_proj 零次——整块
                # tile 切法踩雷。N 维切成两半,tile 形状改变躲开触发区
                # (与 attention kernel 把 M 抬到 128 同款逻辑,这里是
                # 调用层)。数学严格等价(y = cat([A@W1, A@W2])),代价
                # 每 GEMM 多一次 launch。
                # 注:2026-10-08 起不再做 nan_to_num 消毒(用户拍板
                # 删除,省每步 170 次 elementwise launch)。
                wt = weight.t()
                _n = wt.shape[1]
                # 切分条件 = 方阵权重(o_proj [2048,2048] 28 次/轮)∪
                # 词表级大 N(2026-10-09 取证实锤:lm_head [8,2048]@
                # [2048,130560] 每 decode 步产 1-2 整行 NaN,其余全部
                # GEMM 零次——非方阵大 N 同样踩雷,旧条件漏掉了它)。
                # 全量切分把 bf16 基线也拖慢 ~33%(A/B 实测 39.3→26.3),
                # 收窄后每步只多 42 对 launch(其余 ~128 个 GEMM 恢复
                # 整块)。
                if _n >= 2 and (wt.shape[0] == wt.shape[1] or _n >= 65536):
                    _n2 = _n // 2
                    # 注意:两半是输出的左右两段,必须 cat 拼接,不是相加
                    #(相加会变成 N/2 宽的半个输出——真机 profile run
                    # 当场抓出:qkv 输出 1280 宽、split 直接崩)
                    y = torch.cat(
                        [
                            torch.matmul(x, wt[:, :_n2]),
                            torch.matmul(x, wt[:, _n2:]),
                        ],
                        dim=1,
                    )
                else:
                    y = torch.matmul(x, wt)
            else:
                y = _orig(layer, x, weight, bias)
            return y

        _u.default_unquantized_gemm = _patched
        _u._fl_gemm_patched = True
        logger.info(
            "Patched default_unquantized_gemm: split matmul "
            "(iluvatar NaN workaround)"
        )
    except Exception as e:
        logger.warning("Failed to patch default_unquantized_gemm: %s", e)


patch_unquantized_gemm_for_iluvatar()


class IluvatarBackend(Backend):
    """
    Iluvatar backend for operator implementations.

    This backend uses Iluvatar libraries to provide high-performance
    operator implementations for Iluvatar GPUs.
    """

    _available: Optional[bool] = None

    @property
    def name(self) -> str:
        return "iluvatar"

    @property
    def vendor(self) -> Optional[str]:
        return "iluvatar"

    def is_available(self) -> bool:
        """
        Check if Iluvatar hardware and libraries are available.

        This method uses the platform's vendor information to determine
        if the device is an Iluvatar GPU.
        """
        if IluvatarBackend._available is None:
            try:
                from vllm.platforms import current_platform
                # Iluvatar GPUs should be detected via vendor_name
                if hasattr(current_platform, 'vendor_name') and current_platform.vendor_name == "iluvatar":
                    IluvatarBackend._available = True
                else:
                    # Fallback: check if CUDA is available with iluvatar device
                    if torch.cuda.is_available():
                        # Try to detect Iluvatar GPU
                        # Iluvatar GPUs typically expose CUDA-compatible interface
                        # We can check device name if available
                        device_name = torch.cuda.get_device_name(0)
                        if "iluvatar" in device_name.lower():
                            IluvatarBackend._available = True
                        else:
                            IluvatarBackend._available = False

                    else:
                        IluvatarBackend._available = False
            except Exception:
                IluvatarBackend._available = False
        return IluvatarBackend._available

    # ==================== Operator Implementations ====================

    def silu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        """
        SiLU activation followed by element-wise multiplication.

        Args:
            obj: The calling obj (for interface consistency)
            x: Input tensor of shape [..., 2*d]

        Returns:
            Output tensor of shape [..., d]
        """
        from .impl.activation import silu_and_mul_iluvatar

        return silu_and_mul_iluvatar(obj, x)

    def rms_norm(
        self,
        obj,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        RMS normalization.

        Args:
            obj: The calling obj (e.g., RMSNorm layer)
            x: Input tensor
            residual: Optional residual tensor

        Returns:
            Normalized tensor, or tuple of (normalized, residual) if residual is provided
        """
        from .impl.normalization import rms_norm_iluvatar

        return rms_norm_iluvatar(obj, x, residual)

    def rotary_embedding(
        self,
        obj,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_interleaved: bool = False,
        inplace: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embedding.

        Args:
            obj: The calling obj (for interface consistency)
            query: Query tensor
            key: Key tensor
            cos: Cosine cache
            sin: Sine cache
            position_ids: Position indices
            rotary_interleaved: Whether to use interleaved rotary
            inplace: Whether to modify tensors in-place

        Returns:
            Tuple of (embedded_query, embedded_key)
        """
        from .impl.rotary import rotary_embedding_iluvatar

        return rotary_embedding_iluvatar(
            obj,
            query,
            key,
            cos,
            sin,
            position_ids,
            rotary_interleaved=rotary_interleaved,
            inplace=inplace,
        )

    def attention_backend(self, use_mla: bool = False, use_sparse: bool = False) -> str:
        """
        Get the attention backend class path for Iluvatar.

        Args:
            use_mla: Whether to use Multi-head Latent Attention (MLA)
            use_sparse: Whether to use Deepseek Sparse Attention (DSA)

        Returns:
            Fully qualified class path string
        """
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_fl.quantization.kv_int4 import is_kv_int4_enabled

        if is_kv_int4_enabled():
            if use_mla or use_sparse:
                raise NotImplementedError(
                    "KV int4 cache is not supported with MLA or sparse attention"
                )
            return (
                "vllm_fl.dispatch.backends.flaggems.impl.attention."
                "AttentionFLBackend"
            )

        if use_mla:
            if use_sparse:
                return AttentionBackendEnum.FLASHMLA_SPARSE.get_path()
            return AttentionBackendEnum.FLASHMLA.get_path()

        # flash_attn is not available on iluvatar. Use TRITON_ATTN (the vllm
        # default). The tl.make_tensor_descriptor stub and perf model patches
        # are already applied at module level (above), so triton JIT's
        # DependencyFinder can hash the kernel without AttributeError on
        # triton < 3.3.  The kernel itself uses USE_TD=False at runtime, so
        # the stub is never called.
        return AttentionBackendEnum.TRITON_ATTN.get_path()
