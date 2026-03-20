import torch
import cuda_memory
from typing import Optional, Dict, Any

from .config import Config
from . import memory_api

class Allocator:
    _instance_count = 0
    _init_info: Optional[Dict[str, Any]] = None  # 记录初始化参数
    
    def __init__(
        self,
        worker_id: Optional[str] = None,
        page_size: int = Config.get("page_size"),  # 2MB 默认
        device_id: Optional[int] = None,
        virtual_size: int = Config.get("virtual_size"),  # 256GB 默认
    ):
        Allocator._instance_count += 1
        
        # 记录初始化信息
        self._init_config = {
            "worker_id": worker_id,
            "page_size": page_size,
            "device_id": device_id,
            "virtual_size": virtual_size,
            "pid": __import__('os').getpid(),
        }
        
        print(f"[Allocator] Initializing")
        print(f"  Worker ID: {worker_id}")
        print(f"  Page Size: {page_size / 1024 / 1024:.1f} MB")
        print(f"  Physical Device ID: = {device_id}")
        print(f"  Virtual Pool: {virtual_size / 1024 / 1024 / 1024:.1f} GB")
    
    def post_init(
            self, 
            tp_rank: int,
            tp_size: int,
            is_worker: bool = False,
    ):
        # 调用 C++ 初始化
        memory_api.init_allocator(
            worker_id=self._init_config.worker_id,
            page_size=self._init_config.page_size,
            device_id=self._init_config.device_id,
            virtual_size=self._init_config.virtual_size,
        )
        
        # 替换 PyTorch 分配器
        print("[VMM Allocator] Swapping PyTorch CUDA allocator...")
        torch.cuda.memory.change_current_allocator(self.get_pytorch_allocator())
        print("[VMM Allocator] Success!")
        
        # 保存类级别的初始化信息
        Allocator._init_info = self._init_config.copy()

    
    @classmethod
    def get_init_info(cls) -> Optional[Dict[str, Any]]:
        """获取初始化信息（调试用）"""
        return cls._init_info
    
    def get_pytorch_allocator(self):
        so_path = memory_api.__file__
        print(f"[VMM Allocator] Loading symbols from: {so_path}")
        
        try:
            return torch.cuda.memory.CUDAPluggableAllocator(
                so_path, 
                "my_malloc", 
                "my_free"
            )
        except AttributeError:
            raise RuntimeError(
                "PyTorch version too old (<2.0). "
                "CUDAPluggableAllocator not available."
            ) from None

    def reserve_kv_virtual_memory(self, size: int) -> int:
        return memory_api.reserve_kv_virtual_memory(size)

    def map_physical_handle(self, v_addr_offset: int, handle: int, size: int):
        memory_api.map_physical_handle(v_addr_offset, handle, size)

    def unmap_physical_handle(self, v_addr_offset: int, size: int):
        memory_api.unmap_physical_handle(v_addr_offset, size)

    def get_ids_and_handles(self, count: int):
        return memory_api.get_ids_and_handles(count)

    def release_handles(self, count: int):
        memory_api.release_memory(count)

    def request_handle_and_map(self, count):
        return memory_api.request_memory_and_map(count)
    
    def set_block_size_bytes(self, size: int):
        self.block_size_bytes = size

    def get_block_size_bytes(self) -> int:
        return self.block_size_bytes

