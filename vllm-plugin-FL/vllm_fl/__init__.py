# Copyright (c) 2025 BAAI. All rights reserved.

import importlib
import logging
import os
import sys
import threading


# P0 启动预热窗口的真计时放行开关。thread-local:只有启动调优
# 这条线程置真;serving 步期间永远封死(假计时补丁原样生效)。
_real_bench_state = threading.local()


def _real_bench_allowed() -> bool:
    return bool(getattr(_real_bench_state, "allow", False))


def _set_real_bench_allow(value: bool) -> None:
    _real_bench_state.allow = bool(value)


def _patch_flag_gems_triton_import_compat():
    """Allow newer FlagGems to load with the Kunlunxin Triton runtime.

    FlagGems 5.4 registers ``_dirichlet_grad`` at import time and asks Triton
    to resolve ``tl.map_elementwise`` while computing the JIT cache key.  The
    Kunlunxin Triton runtime does not expose that builtin.  vLLM does not use
    this operator and the Kunlunxin dispatch config blacklists it, so provide
    only an import-time sentinel.  If it is ever invoked, fail explicitly
    instead of silently producing an incorrect result.
    """
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return
    if not hasattr(tl, "map_elementwise"):
        def _unsupported_map_elementwise(*args, **kwargs):
            raise NotImplementedError(
                "triton.language.map_elementwise is unavailable on Kunlunxin; "
                "the FlagGems _dirichlet_grad operator must remain blacklisted"
            )

        _unsupported_map_elementwise.__name__ = "map_elementwise"
        _unsupported_map_elementwise.__module__ = "triton.language"
        _unsupported_map_elementwise.__triton_builtin__ = True
        tl.map_elementwise = _unsupported_map_elementwise

    try:
        importlib.import_module("triton.knobs")
    except ModuleNotFoundError as exc:
        if exc.name != "triton.knobs":
            raise
        import types

        knobs = types.ModuleType("triton.knobs")
        knobs.autotuning = types.SimpleNamespace(adjust_block_size=True)
        sys.modules[knobs.__name__] = knobs
        triton.knobs = knobs


_patch_flag_gems_triton_import_compat()

# torch.float4_e2m1fn_x2 exists only in CUDA builds of PyTorch 2.7+.
# vllm.ir.tolerances references it at module level, so we inject a sentinel
# before any vllm.ir import can happen.
if "torch" in sys.modules:
    _torch = sys.modules["torch"]
    if not hasattr(_torch, "float4_e2m1fn_x2"):
        _torch.float4_e2m1fn_x2 = _torch.uint8
else:
    import torch as _torch
    if not hasattr(_torch, "float4_e2m1fn_x2"):
        _torch.float4_e2m1fn_x2 = _torch.uint8
del _torch

from . import version as version  # PyTorch-style: vllm_fl.version.git_version
from vllm_fl.utils import get_op_config as _get_op_config

logger = logging.getLogger(__name__)


def _arm_cpu_platform() -> str | None:
    """Return vLLM's CPU platform on AArch64 hosts, if available."""
    import platform

    if platform.machine().lower() not in {"aarch64", "arm64"}:
        return None
    from vllm.platforms import cpu_platform_plugin

    return cpu_platform_plugin()


def __getattr__(name):
    if name == "distributed":
        import importlib
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _patch_transformers_compat():
    """Patch transformers compatibility for ALLOWED_LAYER_TYPES and tokenizer."""
    import transformers.configuration_utils as cfg
    if not hasattr(cfg, "ALLOWED_LAYER_TYPES"):
        cfg.ALLOWED_LAYER_TYPES = getattr(
            cfg, "ALLOWED_ATTENTION_LAYER_TYPES", ()
        )


def _register_flagcx_connector():
    from vllm.distributed.kv_transfer.kv_connector.factory import (
        KVConnectorFactory,
    )

    for _alias in ("FlagCXConnector", "FlagcxConnector"):
        if _alias not in KVConnectorFactory._registry:
            KVConnectorFactory.register_connector(
                _alias,
                "vllm_fl.distributed.kv_transfer.flagcx_connector",
                "FlagCXConnector",
            )


def _patch_flash_attn_import():
    """Stub vllm.vllm_flash_attn if CUDA flash attention C extensions are missing."""
    import sys
    if "vllm.vllm_flash_attn" in sys.modules:
        return
    try:
        import vllm.vllm_flash_attn  # noqa: F401
    except ImportError:
        import types
        stub = types.ModuleType("vllm.vllm_flash_attn")
        stub.FA2_AVAILABLE = False
        stub.FA3_AVAILABLE = False
        stub.fa_version_unsupported_reason = lambda *a, **kw: "flash_attn C extensions not available"
        stub.flash_attn_varlen_func = None
        stub.get_scheduler_metadata = None
        stub.is_fa_version_supported = lambda *a, **kw: False
        sys.modules["vllm.vllm_flash_attn"] = stub


def _patch_custom_ops():
    """Register fallback schemas when neither vLLM extension ABI is present."""
    for module_name in ("vllm._C", "vllm._C_stable_libtorch"):
        try:
            importlib.import_module(module_name)
            return
        except (ImportError, OSError):
            continue

    try:
        import vllm_fl._C  # noqa: F401
    except (ImportError, OSError) as e:
        logger.debug("Failed to import vllm_fl._C: %s", e)

    from vllm_fl.ops._C_ops_registry import register_op_schemas
    register_op_schemas()


def _init_vendor_device():
    """Apply compatibility hooks that must run before vLLM model imports."""
    from vllm_fl.utils import DeviceInfo

    if DeviceInfo().vendor_name == "kunlunxin":
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.patch_fla_utils import (
            _patch_xpu_get_device,
        )

        _patch_xpu_get_device()


def _patch_flag_gems_runtime_bench():
    """Kill FlagGems on-device runtime benchmarking(K4V4 TTFT 战役)。

    iluvatar 的 triton 后端 'corex' 没有 FlagTune 设备探针/模型包,也没
    有 replay benchmarker:每个首次出现的 kernel 形状都会对全部 autotune
    config 做设备端 event 计时基准,把引擎主循环堵死(step-time 实测:
    单步 ~30 秒,发生在 99.6% 命中档的新形状上,R4 mean 33.7s 全在其
    中)。此补丁让无缓存形状跳过基准、直接取默认配置;已有缓存形状仍
    读持久化调优库,行为不变。仅 env 门控:
    VLLM_FL_NO_RUNTIME_BENCH=1,不设零作用。
    注:无缓存形状会以 1.0 假值入库——此后该形状等效"默认配置",与补丁
    行为一致,无副作用。
    """
    if os.environ.get("VLLM_FL_NO_RUNTIME_BENCH") != "1":
        return
    try:
        # 用 importlib 直取模块:源码版 flag_gems 的 utils/__init__ 会
        # 导出同名装饰器函数 libentry,`from flag_gems.utils import
        # libentry` 会拿到函数而不是模块(实测 AttributeError)。
        _fe = importlib.import_module("flag_gems.utils.libentry")
    except ImportError:
        logger.warning(
            "[vllm_fl] flag_gems not installed; runtime-bench kill skipped"
        )
        return
    if getattr(_fe, "_vllm_fl_bench_killed", False):
        return

    class _FakeBenchmarkProtocol:
        """与 triton 源 BenchmarkProtocol.cache_key 同格式的假协议。

        LibTuner 构造时会读 resolved_benchmark.protocol(源码版
        @libtuner 路径必踩,旧版 @libentry 路径不踩)。缓存键沿用
        真实格式 ("triton_do_bench", warmup, rep),保证 SQLite 键
        语义一致(假计时共用一张表,无害)。
        """

        def __init__(self, warmup_ms, measurement_ms):
            self._key = ("triton_do_bench", warmup_ms, measurement_ms)

        def cache_key(self):
            return self._key

        def as_dict(self):
            return {}

    class _NoBenchmarker:
        def __init__(self, warmup_ms=-1, measurement_ms=-1):
            self.protocol = _FakeBenchmarkProtocol(warmup_ms, measurement_ms)

        def benchmark(self, *args, **kwargs):
            q = kwargs.get("quantiles")
            if q is None and len(args) > 1 and isinstance(args[1], (list, tuple)):
                q = args[1]
            if q:
                return tuple(1.0 for _ in q)
            return 1.0

    _fe_patched_call_count = [0]

    def _fe_patched_resolve(*a, **k):
        # 漏网追踪(VLLM_FL_LEAK_TRACE=1):每次被调用计数并定期打点,
        # 与日志里的 event-timing 警告数对照——警告多而计数少,
        # 说明 411 行的调用绕过了本函数(全局名被别处重绑)。
        if os.environ.get("VLLM_FL_LEAK_TRACE") == "1":
            _fe_patched_call_count[0] += 1
            _c = _fe_patched_call_count[0]
            if _c <= 10 or _c % 20 == 0:
                logger.warning(
                    "[leak-trace] patched resolve called #%d", _c
                )
        return _NoBenchmarker(
            k.get("warmup_ms", -1), k.get("measurement_ms", -1)
        )

    _fe.resolve_benchmarker = _fe_patched_resolve
    _fe._vllm_fl_bench_killed = True
    # 第二条路径:flagtree 协议把 do_bench 装进了 triton Autotuner 的
    # _bench(triton/flagtune/runtime/benchmark_protocol.py),libentry 的
    # resolve_benchmarker 盖不住它 —— piecewise 捕获期实测仍会跑真基准
    # (256MB 缓存冲刷分配,32GB 卡上直接 OOM)。类级别替换 _bench(实例
    # 方法走类查找,同时覆盖 flag_gems LibTuner 与原生 triton autotuner),
    # 返回假 timing:所有 config 并列 → 取默认(第一个)配置。
    try:
        from triton.runtime.autotuner import Autotuner as _TritonAutotuner

        if not getattr(_TritonAutotuner, "_vllm_fl_bench_killed", False):

            def _patched_autotuner_bench(self, *a, **k):
                return (1.0, 1.0, 1.0)

            _TritonAutotuner._bench = _patched_autotuner_bench
            _TritonAutotuner._vllm_fl_bench_killed = True
    except ImportError:
        pass
    # 第三条路径(漏网):flag_gems.flagtune.runtime.device 的方法每次
    # 调用都现场从 triton 源 import resolve_benchmarker,前两刀盖不住
    # (实测:每新形状一条警告 + ~5.3s 事件计时)。把 triton 源的
    # resolve_benchmarker 换成协议保真、基准假化的包装:原函数仍被
    # 调用一次以取得真实 BenchmarkProtocol(缓存键/审计字段不变),
    # 仅把 .benchmark 换成全 1.0 假函数(所有 config 并列 → 取默认)。
    try:
        import warnings as _warnings

        from triton.flagtune.runtime import benchmark_protocol as _bp

        if not getattr(_bp, "_vllm_fl_bench_killed", False):
            _bp_orig_resolve = _bp.resolve_benchmarker

            def _bp_noop_resolve(*args, **kwargs):
                if _real_bench_allowed():
                    # P0 启动预热窗口:临时恢复真基准解析。
                    return _bp_orig_resolve(*args, **kwargs)
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore", RuntimeWarning)
                    _res = _bp_orig_resolve(*args, **kwargs)

                def _fake_bench(kernel_call, quantiles):
                    if quantiles:
                        return tuple(1.0 for _ in quantiles)
                    return 1.0

                return _bp.ResolvedBenchmarker(
                    protocol=_res.protocol,
                    benchmark=_fake_bench,
                )

            _bp.resolve_benchmarker = _bp_noop_resolve
            _bp._vllm_fl_bench_killed = True
            logger.warning(
                "[vllm_fl] VLLM_FL_NO_RUNTIME_BENCH=1: triton-side "
                "resolve_benchmarker neutralized (protocol-preserving "
                "no-op benchmark)"
            )
    except ImportError:
        pass
    logger.warning(
        "[vllm_fl] VLLM_FL_NO_RUNTIME_BENCH=1: flag_gems runtime "
        "benchmarking disabled; uncached shapes use default config"
    )


def register():
    """Register the FL platform."""
    _init_vendor_device()

    # PlatformFL is accelerator-shaped. For the standard FlagGems ARM target,
    # preserve vLLM's stock CPU platform and install kernels in register_model().
    arm_cpu_platform = _arm_cpu_platform()
    if arm_cpu_platform is not None:
        logger.info("[vllm_fl] ARM64 CPU target -> vLLM CPU platform")
        return arm_cpu_platform

    _patch_custom_ops()
    _patch_flag_gems_runtime_bench()
    _patch_flash_attn_import()
    _patch_transformers_compat()

    # Model-specific platform patches
    from vllm_fl.patches.glm_moe_dsa import apply_platform_patches as glm5_platform
    glm5_platform()

    # Note: FlagCX connector registration is deferred to register_model()
    # to avoid circular imports during VllmConfig.__post_init__ in spawned
    # subprocesses.

    multiproc_method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if multiproc_method is None:
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    _get_op_config()

    return "vllm_fl.platform.PlatformFL"

def register_quant_linear():
    from vllm.platforms import current_platform
    # vllm.model_executor.kernels.linear triggers cutlass_scaled_mm_supports_fp8
    # at module level, which requires torch.ops._C — not available on these
    # platforms.
    if current_platform.device_type in {"musa", "gcu"}:
        return
    from vllm_fl.quantization.quant_linear import add_oot_quant_kernel
    add_oot_quant_kernel()

def register_router():
    from vllm.platforms import current_platform
    # fused_moe import chain triggers cutlass_scaled_mm_supports_fp8 on MUSA
    if current_platform.device_type == "musa":
        return
    from vllm_fl.utils import is_oot_enabled
    if not is_oot_enabled():
        return
    from vllm_fl.ops.fused_moe.router import replace_router_with_fl
    replace_router_with_fl()


def _register_gdn_packed_decode_patch() -> bool:
    """Install the packed GDN fix when this vLLM build provides it.

    Vendor images may omit vLLM's FLA package or route GDN through a different
    implementation. Keep the compatibility hook capability-based: any build
    carrying the vulnerable kernel is patched, while builds without the
    required module or symbol remain untouched.
    """
    try:
        patch_module = importlib.import_module("vllm_fl.patches.gdn_packed_decode")
        patch_fn = patch_module.patch_vllm_packed_gdn_beta
    except (ImportError, AttributeError) as exc:
        logger.debug("Packed GDN decode patch is unavailable: %s", exc)
        return False

    return patch_fn()


def register_model():
    """Register FL-specific models not yet upstream."""
    # General plugins are loaded independently in spawned model-inspection and
    # worker processes, so all runtime compatibility hooks must be idempotent.
    from vllm_fl.patches.moe_sum import patch_vllm_moe_sum
    from vllm_fl.patches.qwen3_5_text import apply_qwen3_5_text_patches

    apply_qwen3_5_text_patches()

    from vllm.platforms import current_platform
    if current_platform.device_type == "cpu" and _arm_cpu_platform() is not None:
        from vllm_fl.patches.arm_cpu_gdn import (
            apply_arm_cpu_gdn_state_indices_patch,
        )

        apply_arm_cpu_gdn_state_indices_patch()

        # FlagGems owns the generic Triton operator. This plugin owns vLLM's
        # checkpoint metadata and kernel-lifecycle integration.
        try:
            import flag_gems
        except ModuleNotFoundError as error:
            if error.name != "flag_gems":
                raise
            logger.warning(
                "[vllm_fl] FlagGems is not installed; ARM packed W4A8 "
                "integration is disabled and other vLLM paths are unchanged"
            )
            return
        if flag_gems.vendor_name != "arm":
            logger.warning(
                "[vllm_fl] FlagGems selected vendor %r, not 'arm'; ARM CPU "
                "runtime integration was not installed",
                flag_gems.vendor_name,
            )
            return

        from vllm_fl.quantization.arm_cpu_w4a8 import (
            install_arm_cpu_packed_w4a8,
        )

        install_arm_cpu_packed_w4a8()
        return

    patch_vllm_moe_sum()

    _register_flagcx_connector()

    # Register OOT quant kernels so kernel selection can find them
    register_quant_linear()
    register_router()

    _register_gdn_packed_decode_patch()

    # Register GLM-5 (GlmMoeDsa) — config not yet upstream
    try:
        from vllm.transformers_utils.config import _CONFIG_REGISTRY

        from vllm_fl.configs.glm_moe_dsa import GlmMoeDsaConfig
        _CONFIG_REGISTRY["glm_moe_dsa"] = GlmMoeDsaConfig

        #from vllm_fl.patches.glm_moe_dsa import apply_model_patches as glm5_model
        #glm5_model()
    except Exception as e:
        logger.error(f"Register GlmMoeDsa model error: {str(e)}")
