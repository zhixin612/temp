import math
import os
import atexit
from typing import List, Optional, Dict, Any, Tuple
import warnings

import torch

# 导入子模块
from .Allocator import Allocator
from .utils import generate_worker_id, get_base_device
from .config import Config, MemoryManagerDeviceConfig  # 直接使用 config.py 的配置

# 全局状态
_instance: Optional[Allocator] = None
_initialized = False


def _get_config(**override_kwargs) -> Dict[str, Any]:
    """合并配置：显式参数 > config.py 配置"""
    cfg = {
        'worker_id': generate_worker_id(),
        'page_size': Config.get('page_size', 2 * 1024 * 1024),  # 2MB
        'device_id': get_base_device(),
        'virtual_size': Config.get('virtual_size', 256 * 1024 * 1024 * 1024),  # 256GB
    }
    cfg.update(override_kwargs)  # 显式参数覆盖
    return cfg


def get_allocator() -> Allocator:
    """
    获取全局 Allocator 实例（自动初始化如果尚未初始化）
    
    自动初始化会使用 config.py 的配置。
    如需自定义参数，请先调用 init_allocator()。
    """
    global _instance, _initialized
    
    if not _initialized:
        cfg = _get_config()
        _instance = Allocator(**cfg)
        _initialized = True
    
    return _instance


def is_initialized() -> bool:
    """检查是否已初始化"""
    return _initialized


# ============ 公共 API 导出 ============

__all__ = [
    'is_initialized',
    'Config',
    'MemoryManager',
    'MemoryManagerDeviceConfig',
    'VMMBlockPool',
    'get_memory_manager',
    'reserve',
    'map_handle',
    'unmap_handle',
    'get_ids_and_handles',
    'get_tp_size',
    'is_worker',
    'release_handles_by_ids',
    'release_handles',
    'request_handle_and_map',
    'post_init',
    'start_memory_manager',
    'shutdown',
    'shutdown_memory_manager',
]

# 导出实例（自动初始化）
allocator: Allocator = get_allocator()

# ============ 便捷函数（直接操作单例） ============

# only for FlashAttn now
def reserve(kv_cache_shape: Tuple[int, ...], # (2, num_blocks, block_size, num_kv_heads, head_size)
            block_size: int,
            dtype: torch.dtype,
            device: str,
            num_layers: int
) -> List[torch.Tensor]:
    num_kv = 2

    if len(kv_cache_shape) <= 3 or kv_cache_shape[0] != num_kv or kv_cache_shape[2] != block_size:
        raise ValueError(f"Unsupported kv cache shape: {kv_cache_shape}")

    # FlashAttn (num_kv, num_blocks, block_size, num_heads, head_size)
    if kv_cache_shape[0] == num_kv:
        blocks_dim_idx = 1
    else:
        raise ValueError(f"Unsupported kv cache shape: {kv_cache_shape}")

    required_blocks = kv_cache_shape[blocks_dim_idx]

    # 总显存
    gpu_mem_bytes = torch.cuda.get_device_properties(device).total_memory
    # 总显存分到每一层和kv（2），每部分有多少
    gpu_mem_bytes_per_layer_k_or_v = gpu_mem_bytes // num_layers // num_kv
    # 圆整到2MB
    page_size = Config.get("page_size")
    gpu_mem_bytes_per_layer_k_or_v = (gpu_mem_bytes_per_layer_k_or_v // page_size) * page_size

    # 每个block的内存（block_size * num_kv_heads * head_size * byte_size）
    block_mem_bytes = math.prod(kv_cache_shape[2:]) * dtype.itemsize
    # 每层可用的block数量
    assert gpu_mem_bytes_per_layer_k_or_v % (block_mem_bytes * 2) == 0, "2MB % (block_bytes * 2) != 0"
    num_blocks_per_layer = gpu_mem_bytes_per_layer_k_or_v // block_mem_bytes
    
    if required_blocks > num_blocks_per_layer:
        warnings.warn(
            f"警告：需要 {required_blocks} 个块，但每层仅有 {num_blocks_per_layer} 个可用块。"
        )

    size = gpu_mem_bytes_per_layer_k_or_v * num_kv // dtype.itemsize
    raw_kv_tensors = allocator.reserve_kv_virtual_memory(size, dtype.itemsize, num_layers, blocks_dim_idx)
    
    actual_kvcache_shape: List[int] = list(kv_cache_shape)
    actual_kvcache_shape[blocks_dim_idx] = required_blocks
    
    layer_num_eles = math.prod(actual_kvcache_shape)
    
    num_heads = actual_kvcache_shape[3]
    head_size = actual_kvcache_shape[4]
    
    # 构建物理连续块的形状: (num_blocks, 2, block_size, num_heads, head_size)
    physical_shape = (required_blocks, 2, block_size, num_heads, head_size)
    
    kv_tensors = [
        raw_t.view(dtype=dtype)[:layer_num_eles]
             .view(*physical_shape)
             .permute(1, 0, 2, 3, 4)  # 转换回 (2, num_blocks, block_size, num_heads, head_size)
        for raw_t in raw_kv_tensors
    ]
    return kv_tensors

def map_handle(v_addr_offsets: List[int], handles: List[int]):
    """映射物理句柄到虚拟地址"""
    allocator.map_physical_handle(v_addr_offsets, handles)

def unmap_handle(v_addr_offset: int):
    """取消映射"""
    allocator.unmap_physical_handle(v_addr_offset)

def get_ids_and_handles(count: int):
    """获取分配器 ID 和句柄"""
    return allocator.get_ids_and_handles(count)

def get_tp_size() -> int:
    return allocator.get_tp_size()
    
def is_worker() -> bool:
    return allocator.is_worker()

def release_handles_by_ids(ids: list[int]):
    """通过id释放一定数量的句柄返回给manager"""
    return allocator.release_handles_by_ids(ids)

def release_handles(count: int):
    """释放分配器句柄并返还给manager"""
    allocator.release_handles(count)

def request_handle_and_map(count: int) :
    """请求句柄并提交map任务,用于global tensor"""
    return allocator.request_handle_and_map(count)

def post_init(tp_rank: int, tp_size: int, is_worker:bool = False):
    allocator.post_init(tp_rank, tp_size, is_worker)

def shutdown():
    allocator.shutdown()

atexit.register(shutdown)

try:
    from .block_pool import VMMBlockPool
except ModuleNotFoundError:
    VMMBlockPool = None
from .manager import MemoryManager, get_memory_manager, start_memory_manager, shutdown_memory_manager
