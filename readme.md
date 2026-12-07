# readme

# 实验环境

本次实验使用的是组委会提供的镜像，官方复现时，请确保在组委会提供的镜像下，以下是目录说明：

- 模型：/workspace/MiniCPM5\-2B

- evalscope 评测数据集：/workspace/evalscope\-datasets/math\_500

- vllm\-plugin\-FL：/workspace/vllm\-plugin\-FL

- FlagGems：/workspace/FlagGems

硬件：天数V150（显存32GB） 沐曦C500（显存64GB）均是单卡实验。

# 编译流程

1. 首先将vllm\-plugin\-FL上传至 /workspace目录下

2. 然后，执行以下命令进行源码编译

```Shell
cd /workspace/vllm-plugin-FL
pip install -e. --no-build-isolation 
```

# 复现流程

## 天数平台

1. 首先，启动vllm serve,请执行以下命令

```Shell
cd /workspace
export VLLM_PLUGINS=fl
export VLLM_FL_NO_RUNTIME_BENCH=1
export VLLM_FL_KV_INT4=1
vllm serve /workspace/MiniCPM5-2B \
  --port 9031 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --served-model-name minicpm \
  --gpu-memory-utilization 0.85 \
  --max-model-len 131072
```

2. 启动完成后，可进行精度测试与benchmark测试。

3. 精度测试脚本，评测数据集指定：math\_500的level3子集。

```Shell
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
  --work-dir /workspace/evalscope-datasets/level3 \
  --ignore-errors
```

4. benchmark评测命令

```Shell
cd /workspace
python3 /workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
  --model /workspace/MiniCPM5-2B \
  --served-model-name minicpm \
  --port 9031 \
  --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]'
```

## 沐曦平台

1. 首先，启动vllm serve,请执行以下命令

```Shell
cd /workspace
export VLLM_PLUGINS=fl
export VLLM_FL_W8A8_ONLINE=1
export VLLM_FL_FAST_SAMPLER=1
export VLLM_FL_FLAGOS_BLACKLIST_APPEND=topk
vllm serve /workspace/MiniCPM5-2B \
  --port 9031 \
  --served-model-name minicpm \
  --gpu-memory-utilization 0.85 \
  --max-model-len 131072
```

2. 启动完成后，可进行精度测试与benchmark测试。

3. 精度测试脚本，评测数据集指定：math\_500的level3子集。

```Shell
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
  --work-dir /workspace/evalscope-datasets/level3 \
  --ignore-errors
```

4. benchmark评测命令

```Shell
cd /workspace
python3 /workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
  --model /workspace/MiniCPM5-2B \
  --served-model-name minicpm \
  --port 9031 \
  --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]'
```





