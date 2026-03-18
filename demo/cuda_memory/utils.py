import hashlib
import os
import socket
from typing import Optional
import uuid

def get_true_physical_device():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cvd_str = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    physical_cards = cvd_str.split(",")
    device_id = int(physical_cards[local_rank])
    
    return device_id

def generate_worker_id(prefix: Optional[str] = None) -> str:
    """
    生成唯一的 Worker ID
    
    Args:
        prefix: 可选前缀（如 "vllm", "worker"）
    
    Returns:
        唯一标识符字符串
    """
    # 组合多个熵源确保唯一性
    components = [
        str(uuid.uuid4()),           # 随机 UUID
        str(os.getpid()),            # 进程 ID
        socket.gethostname(),        # 主机名
        str(os.environ.get("RANK", "0")),  # 分布式 Rank
    ]
    
    raw_id = "_".join(components)
    
    # 可选：缩短为哈希
    short_id = hashlib.sha256(raw_id.encode()).hexdigest()[:16]
    
    if prefix:
        return f"{prefix}_{short_id}"
    return short_id

