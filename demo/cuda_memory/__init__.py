import os
from typing import Optional, Dict, Any

# 导入子模块
from .Allocator import Allocator
from .utils import generate_worker_id, get_true_physical_device
from .config import Config  # 直接使用 config.py 的配置

# 全局状态
_instance: Optional[Allocator] = None
_initialized = False


def _get_config(**override_kwargs) -> Dict[str, Any]:
    """合并配置：显式参数 > config.py 配置"""
    cfg = {
        'worker_id': generate_worker_id(),
        'page_size': Config.get('page_size', 2 * 1024 * 1024),  # 2MB
        'device_id': get_true_physical_device(),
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
    'is_initialized'
]

# 导出实例（自动初始化）
allocator: Allocator = get_allocator()

# ============ 便捷函数（直接操作单例） ============

def reserve(size: int) -> int:
    """预留虚拟内存"""
    return allocator.reserve_virtual_memory(size)

def map_handle(v_addr_offset: int, handle: int, size: int):
    """映射物理句柄到虚拟地址"""
    allocator.map_physical_handle(v_addr_offset, handle, size)

def unmap_handle(v_addr_offset: int, size: int):
    """取消映射"""
    allocator.unmap_physical_handle(v_addr_offset, size)

def get_handles(count: int):
    """获取分配器 ID 和句柄"""
    return allocator.get_ids_and_handles(count)

def release_memory(count: int):
    """释放分配器内存"""
    allocator.release_handles(count)

def request_handles_and_map(count: int) :
    return allocator.request_handle_and_map(count)