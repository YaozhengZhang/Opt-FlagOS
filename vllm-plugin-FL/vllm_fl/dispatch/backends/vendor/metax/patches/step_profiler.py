# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""沐曦步级 profiler(VLLM_FL_STEP_PROFILE=1,默认关,只沐曦生效)。

分段窗口循环:每 VLLM_FL_STEP_PROFILE_STEPS(默认 1000)步关表导出一次
到 /tmp/step_profile_table_NN.txt,随即开新窗口继续采,直到 serve 停止;
收尾时当前不满一段的残段也会导出。崩了/杀错了只丢当前段,前面账本都在。

为什么分段:大事件量的单次关表(几千步)在本平台 kineto 收尾上超时/
原生崩溃(4200 步单窗口导出曾成功但收尾极慢,16K 更长场次不可靠);
1000 步一段 = 安全事件量 + 全场覆盖 + 每段即落盘。

坑(真机实测教训,勿删):
- 必须 patch ModelRunnerFL(插件 runner 全量覆盖,patch GPUModelRunner 无效)。
- 惰性进入 + atexit/信号兜底:env 泄漏进非 serve 进程时不进 profiler;
  SIGTERM/SIGINT 触发残段落盘,SIGKILL 不触发。杀进程须命中 EngineCore
  (pkill -f "vllm serve" 只打到 APIServer)。
- 本平台 profiler 开着时 key_averages() 返回空 → 只能关表后写,禁止
  边采边读。
- profiler 只用于诊断,勿与吞吐验收混跑(小内核风暴会被 kineto 放大)。
"""

import atexit
import os
import signal

import torch

from vllm_fl.worker.model_runner import ModelRunnerFL as _Runner

_state = {"entered": False, "done": False, "n": 0, "window": 0, "prof": None}


def _new_prof():
    return torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    )


def _dump_current():
    prof = _state["prof"]
    if prof is None:
        return
    _state["prof"] = None
    try:
        prof.__exit__(None, None, None)
        path = f"/tmp/step_profile_table_{_state['window']:02d}.txt"
        with open(path, "w") as f:
            f.write(prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=60))
        print(f"[step-profile] 窗口 {_state['window']} 完成"
              f"({_state['n']} 步) -> {path}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[step-profile] 窗口导出失败: {e}", flush=True)


def _finish():
    if _state["done"]:
        return
    _state["done"] = True
    if _state["entered"]:
        _dump_current()


def _sig_handler(signum, frame):
    """EngineCore 收到 SIGTERM/SIGINT 时把残段收尾落盘再退出。"""
    _finish()
    raise SystemExit(0)


def _install() -> bool:
    if os.environ.get("VLLM_FL_STEP_PROFILE") != "1":
        return False
    try:
        steps = int(os.environ.get("VLLM_FL_STEP_PROFILE_STEPS", "1000"))
    except ValueError:
        steps = 1000

    _orig = _Runner.execute_model
    if getattr(_orig, "_step_profiled", False):
        return True

    def wrapped(self, *args, **kwargs):
        # 惰性进入:首个真实步才开表(泄漏进 bench 进程时永不进入)
        if not _state["entered"]:
            _state["entered"] = True
            _state["prof"] = _new_prof()
            _state["prof"].__enter__()
            atexit.register(_finish)
            # 仅在真正采集的进程(EngineCore 主线程)挂信号处理器;
            # APIServer 只 import 不进入,不覆盖 uvicorn 的退出处理。
            for _sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    signal.signal(_sig, _sig_handler)
                except Exception:  # noqa: BLE001
                    pass
            print(f"[step-profile] 开始采集:窗口 {steps} 步/循环到 serve 停止 "
                  f"(EngineCore pid={os.getpid()})", flush=True)
        out = _orig(self, *args, **kwargs)
        _state["n"] += 1
        if steps > 0 and _state["n"] >= steps:
            _dump_current()
            _state["n"] = 0
            _state["window"] += 1
            _state["prof"] = _new_prof()
            _state["prof"].__enter__()
            print(f"[step-profile] 窗口 {_state['window']} 开始", flush=True)
        return out

    wrapped._step_profiled = True
    _Runner.execute_model = wrapped
    print("[step-profile] 钩子已安装(ModelRunnerFL.execute_model)", flush=True)
    return True


_install()
