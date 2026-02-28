import argparse
import subprocess
import os
import sys
import logging

logger = logging.getLogger(__name__)

def main():
    # 1. 定义参数解析，让参数有“名分”
    parser = argparse.ArgumentParser(description="启动 vLLM 服务")
    
    # 显式定义的动态参数
    parser.add_argument("--gpu-util", type=float, default=0.95, help="GPU 显存占用率 (0.0 - 1.0)")
    parser.add_argument("--port", type=int, default=9001, help="服务端口号")
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-8B", help="模型路径或名称")
    parser.add_argument("--gpu-id", type=str, default="0", help="指定可见的 GPU ID (例如 0 或 0,1)")
    parser.add_argument("--tp", type=int, default=1, help="Tensor Parallel Size(TP)")
    parser.add_argument("--pp", type=int, default=1, help="Pipeline Parallel Size(PP)")

    args = parser.parse_args()

    # 2. 准备环境变量
    env = os.environ.copy()
    env["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_id  # 在这里控制使用哪块卡

    # 3. 组装 vLLM 命令 (列表形式比字符串拼接更安全)
    cmd = [
        "vllm", "serve", args.model,
        "--served-model-name", "LLM",
        "--max-model-len", "32768",
        "--max-num-seqs", "1000",
        "--max-num-batched-tokens", "32768",
        "--block-size", "16",
        "--tensor-parallel-size", str(args.tp),
        "--pipeline-parallel-size", str(args.pp),
        "--gpu-memory-utilization", str(args.gpu_util), # 使用传入的参数
        "--no-enable-chunked-prefill",
        "--trust-remote-code",
        "--enforce-eager",
        "--seed", "42",
        "--host", "0.0.0.0",
        "--port", str(args.port) # 使用传入的参数
    ]
    if "ENABLE_KVCACHED" not in env.keys() or env["ENABLE_KVCACHED"] == "False":
        cmd.append("--enable-prefix-caching")
    else:
        cmd.append("--no-enable-prefix-caching")

    logger.info(f"🚀 Starting vLLM on GPU {args.gpu_id} \n {cmd} ")
    
    # 4. 执行命令
    # subprocess.run 会阻塞当前进程，直到 vLLM 结束
    try:
        subprocess.run(cmd, env=env, check=True)
    except KeyboardInterrupt:
        logger.info("\n🛑 Service stopped by user.")

if __name__ == "__main__":
    main()
