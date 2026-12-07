#!/bin/bash
# 复测 + 吞吐一条龙:精度评测 → 吞吐基准 → 总结。
# 用法:nohup bash /workspace/vllm-plugin-FL-main/verify_bench.sh \
#         > /workspace/verify_bench.log 2>&1 &
# 下课回来看:tail -60 /workspace/verify_bench.log

EVAL_LOG=/workspace/eval_math500_level3.log
BENCH_LOG=/workspace/bench_throughput.log

echo "=========================================="
echo " 复测 + 吞吐 开始:$(date)"
echo "=========================================="

# ① 指纹快照 + serve 健康检查
echo ""
echo "=== ① 指纹快照 ==="
cd /workspace/vllm-plugin-FL-main || exit 1
md5sum vllm_fl/dispatch/backends/vendor/iluvatar/iluvatar.py \
       vllm_fl/dispatch/backends/vendor/iluvatar/impl/normalization.py \
       vllm_fl/dispatch/config/iluvatar.yaml \
       vllm_fl/dispatch/backends/flaggems/impl/attention.py \
       vllm_fl/quantization/kv_int4/ops.py \
       vllm_fl/quantization/kv_int4/attention.py
env | grep VLLM_FL || true

echo ""
echo "--- serve 健康检查 ---"
if curl -s --max-time 5 http://127.0.0.1:9031/v1/models > /dev/null; then
    echo "[OK] serve 存活"
else
    echo "[FAIL] serve 没起来!先起 serve 再跑本脚本。"
    exit 1
fi

# ② 精度评测
echo ""
echo "=== ② evalscope 精度评测(math_500 Level 3,limit 10)==="
cd /workspace
evalscope eval \
  --model minicpm \
  --api-url http://127.0.0.1:9031/v1/chat/completions \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets math_500 \
  --dataset-args '{"math_500": {"dataset_id": "/workspace/evalscope-datasets/math_500", "subset_list": ["Level 3"]}}' \
  --eval-batch-size 8 \
  --timeout 3600 \
  --generation-config '{"temperature": 1.0, "top_p": 0.95, "max_tokens": 32768}' \
  --work-dir /workspace/evalscope-datasets/level3_int8 \
  --ignore-error 2>&1 | tee "$EVAL_LOG"
echo "[eval 退出码: $?]"

# ③ 吞吐基准
echo ""
echo "=== ③ 吞吐基准 ==="
cd /workspace
BENCH=/workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py
[ -f "$BENCH" ] || BENCH=/workspace/vllm-plugin-FL-main/benchmarks/benchmark_throughput_serve.py
[ -f "$BENCH" ] || { echo "[FAIL] 找不到 benchmark_throughput_serve.py"; exit 1; }
python3 "$BENCH" \
  --model /workspace/MiniCPM5-2B \
  --served-model-name minicpm \
  --port 9031 \
  --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]' 2>&1 | tee "$BENCH_LOG"
echo "[bench 退出码: $?]"

# ④ 总结
echo ""
echo "=========================================="
echo " ④ 总结(精度最后 30 行)"
echo "=========================================="
tail -30 "$EVAL_LOG"
echo ""
echo "=========================================="
echo " ④ 总结(吞吐最后 30 行)"
echo "=========================================="
tail -30 "$BENCH_LOG"
echo ""
echo "=========================================="
echo " 全部完成:$(date)"
echo " 分段日志: $EVAL_LOG / $BENCH_LOG"
echo "=========================================="
