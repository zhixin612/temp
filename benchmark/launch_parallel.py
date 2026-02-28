import argparse
import subprocess
import time
import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from utils.logger_config import setup_logging
import logging

def main():
    setup_logging()
    logger = logging.getLogger(__name__)
    
    parser = argparse.ArgumentParser(description="并行启动多个vLLM服务")
    parser.add_argument("--enable-kvcached", action="store_true")
    args = parser.parse_args()

    instances = [
        {"gpu_id": "0", "port": 9001, "model": "OpenOneRec/OneRec-8B", "util": 0.9, "tp": 1, "pp": 1},
        {"gpu_id": "0", "port": 9002, "model": "OpenOneRec/OneRec-8B", "util": 0.9, "tp": 1, "pp": 1},
    ]

    if not args.enable_kvcached:
        os.environ["ENABLE_KVCACHED"] = "False"
        os.environ["KVCACHED_AUTOPATCH"] = "0"
        total_util = sum(ins["util"] for ins in instances)
        if total_util > 0.98:
            print(f"Error: Total GPU utilization ({total_util:.2f}) exceeds available capacity (0.98)", file=sys.stderr)
            sys.exit(1)
    else:
        os.environ["ENABLE_KVCACHED"] = "True"
        os.environ["KVCACHED_AUTOPATCH"] = "1"

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    processes = []
    log_files = []

    try:
        for cfg in instances:
            gpu_str = str(cfg['gpu_id']).replace(',', '_')
            stdout_log = open(log_dir / f"gpu{gpu_str}_port{cfg['port']}.out", "w")
            stderr_log = open(log_dir / f"gpu{gpu_str}_port{cfg['port']}.err", "w")
            log_files.extend([stdout_log, stderr_log])

            cmd = [
                "python", "base_serve.py",
                "--model", cfg["model"],
                "--gpu-id", str(cfg['gpu_id']),
                "--port", str(cfg['port']),
                "--gpu-util", str(cfg["util"]),
                "--tp", str(cfg.get("tp", 1)),
                "--pp", str(cfg.get("pp", 1))
            ]
            
            p = subprocess.Popen(cmd, stdout=stdout_log, stderr=stderr_log)
            processes.append(p)
            logger.info(f"[PID: {p.pid}] GPU [{cfg['gpu_id']}] @ Port {cfg['port']}")

        logger.info("所有实例已启动，按 Ctrl+C 关闭")
        
        while True:
            time.sleep(5)

    except KeyboardInterrupt:
        logger.info("正在关闭...")
        for p in processes:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    finally:
        for f in log_files:
            f.close()

if __name__ == "__main__":
    main()