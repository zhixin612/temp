export VLLM_USE_V1=1

# Serve the model and disable CUDA graphs via the enforce-eager flag
export VLLM_NO_USAGE_STATS=1
vllm serve "Qwen/Qwen3-0.6B" --enforce-eager --gpu-memory-utilization 0.3 --no-enable-prefix-caching --tensor-parallel-size 2
