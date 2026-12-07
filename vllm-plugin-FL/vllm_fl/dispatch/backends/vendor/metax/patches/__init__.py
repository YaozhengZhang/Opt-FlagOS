from . import accelerator_compat
from . import functorch_config_patch
from . import fix_standalone_compile
from . import pynccl_wrapper
from . import cuda_wrapper
from . import utils_patch
from . import chunk_delta_h
from . import topk_topp_sampler
from . import fast_sampler  # noqa: F401 — VLLM_FL_FAST_SAMPLER=1 快速采样链(env 开时覆盖 topk_topp_sampler)
from . import gdn_linear_attn  # noqa: F401 — register MacaGatedDeltaNetAttention
from . import w8a8_online  # noqa: F401 — VLLM_FL_W8A8_ONLINE=1 在线 W8A8 钩子
from . import step_profiler  # noqa: F401 — VLLM_FL_STEP_PROFILE=1 步级 profiler

# --------------------------------------------------
# MetaX C550 does not support third-party Triton kernels (Triton upgrade required).
# Disable them so FLA decode ops (fused_recurrent_gated_delta_rule etc.) fall back
# to the non-Triton path handled by mcoplib, producing correct output.
# TODO: remove when MetaX Triton support is available.
import vllm.utils.import_utils as iu
iu.has_triton_kernels = lambda: False
