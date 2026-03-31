export VLLM_NO_USAGE_STATS=1
export VLLM_USE_V1=1

vllm serve "/root/share/models/Qwen3-0.6B" \
    --enforce-eager \
    --gpu-memory-utilization 0.3 \
    --no-enable-prefix-caching \
    --tensor-parallel-size 1 \
    --port 8001
