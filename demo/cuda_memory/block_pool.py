import threading
import json
import zmq
import math
import os
from typing import Any, List, Iterable, Optional, Set, Dict

from .config import Config
from .logger import logger
from . import (
    map_handle, unmap_handle, get_ids_and_handles, 
    release_handles_by_ids, get_tp_size
)
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.distributed.kv_events import KVCacheEvent


class VMMPage:
    def __init__(self, page_id: int, blocks_per_page: int, assigned_blocks: Iterable[int]):
        self.page_id = page_id
        self.blocks_per_page = blocks_per_page
        self.free_blocks: Set[int] = set(assigned_blocks)
        self.handle_ids: List[int] = []

    @property
    def is_full(self) -> bool: 
        return len(self.free_blocks) == 0
        
    @property
    def is_empty(self) -> bool: 
        return len(self.free_blocks) == self.blocks_per_page


class VMMBlockPool:
    def __init__(self, 
                 num_gpu_blocks: int, 
                 block_size: int, 
                 num_layers: int,
                 block_size_bytes: int,
                 layer_bytes: int, 
                 enable_caching: bool, enable_kv_cache_events: bool = False) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.num_layers = num_layers
        self.tp_size = get_tp_size()
        self.page_size = Config.get("page_size")
        self.block_size = block_size
        self.block_size_bytes = block_size_bytes
        self.layer_bytes = layer_bytes
        self.blocks_per_page = self.page_size // self.block_size_bytes
        self.null_block = None
        
        self.min_maintain_blocks = Config.get("min_maintain_blocks", 100)
        self.max_maintain_blocks = Config.get("max_maintain_blocks", 200)

        self.pages: Dict[int, VMMPage] = {}
        self.free_pages, self.partially_used_pages, self.full_pages = set(), set(), set()
        self.block_to_page: Dict[int, int] = {}
        
        self.max_pages = self.num_gpu_blocks // self.blocks_per_page
        self.unmapped_pages: Set[int] = set(range(self.max_pages))
        
        self.running = True
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

        if self.tp_size > 1:
            self.zmq_context = zmq.Context()
            self.pub_socket = self.zmq_context.socket(zmq.PUB)
            ipc_path = f"ipc:///tmp/vmm_pool_{os.getpid()}.sock"
            self.pub_socket.bind(ipc_path)
            Config.set("broadcast_url", ipc_path)

        self.watermark_thread = threading.Thread(target=self._watermark_loop, daemon=True)
        self.watermark_thread.start()

    def _broadcast(self, msg: dict):
        self.pub_socket.send_string(json.dumps(msg))

    def _execute_map(self, page_ids: List[int]):
        for pid in page_ids:
            handles_info = get_ids_and_handles(self.num_layers)
            h_ids, h_vals = zip(*handles_info)
            self.pages[pid].handle_ids = list(h_ids)
            offsets = [l * self.layer_bytes + pid * self.page_size for l in range(self.num_layers)]
            map_handle(offsets, list(h_vals))

    def _execute_unmap(self, page_ids: List[int]):
        for pid in page_ids:
            for l in range(self.num_layers):
                unmap_handle(l * self.layer_bytes + pid * self.page_size)
            release_handles_by_ids(self.pages[pid].handle_ids)
            del self.pages[pid]

    def _watermark_loop(self):
        while self.running:
            with self.condition:
                while self.running and self.min_maintain_blocks <= self.get_num_free_blocks() <= self.max_maintain_blocks:
                    self.condition.wait()
                if not self.running: break
                
                free_count = self.get_num_free_blocks()
                
                if free_count < self.min_maintain_blocks:
                    num = math.ceil((self.min_maintain_blocks - free_count) / self.blocks_per_page)
                    new_ids = []
                    for _ in range(num):
                        if not self.unmapped_pages:
                            break  
                        
                        pid = self.unmapped_pages.pop()
                        new_ids.append(pid)
                        
                        start_block = pid * self.blocks_per_page
                        assigned_blocks = [start_block + i for i in range(self.blocks_per_page)]
                        
                        self.pages[pid] = VMMPage(pid, self.blocks_per_page, assigned_blocks)
                        self.free_pages.add(pid)
                        
                    if new_ids:
                        if self.tp_size > 1:
                            all_offsets = [l * self.layer_bytes + pid * self.page_size for pid in new_ids for l in range(self.num_layers)]
                            self._broadcast({"cmd": "MAP", "offsets": all_offsets})
                        else:
                            self._execute_map(new_ids)
                        
                elif free_count > self.max_maintain_blocks:
                    num = math.floor((free_count - self.max_maintain_blocks) / self.blocks_per_page)
                    del_ids = []
                    for _ in range(min(num, len(self.free_pages))):
                        pid = self.free_pages.pop()
                        del_ids.append(pid)
                        self.unmapped_pages.add(pid)
                        
                    if del_ids:
                        if self.tp_size > 1:
                            all_offsets = [l * self.layer_bytes + pid * self.page_size for pid in del_ids for l in range(self.num_layers)]
                            self._broadcast({"cmd": "UNMAP", "offsets": all_offsets})
                        else:
                            self._execute_unmap(del_ids)
                        
                self.condition.notify_all()

    def get_num_free_blocks(self) -> int:
        return sum(len(self.pages[p].free_blocks) for p in self.partially_used_pages) + len(self.free_pages) * self.blocks_per_page

    def get_new_blocks(self, num_blocks: int) -> list["KVCacheBlock"]:
        res = []
        with self.condition:
            while len(res) < num_blocks:
                if self.get_num_free_blocks() == 0:
                    self.condition.notify()
                    self.condition.wait()
                    continue

                for pool in [self.partially_used_pages, self.free_pages]:
                    for pid in list(pool):
                        page = self.pages[pid]
                        if pid in self.free_pages:
                            self.free_pages.remove(pid)
                            self.partially_used_pages.add(pid)
                        
                        while page.free_blocks and len(res) < num_blocks:
                            bid = page.free_blocks.pop()
                            res.append(bid)
                            self.block_to_page[bid] = pid
                            
                        if page.is_full:
                            self.partially_used_pages.remove(pid)
                            self.full_pages.add(pid)
                            
                        if len(res) == num_blocks: break
                    if len(res) == num_blocks: break
                
                self.condition.notify()
                
        return [KVCacheBlock(block_id=b) for b in res]

    def free_blocks(self, ordered_blocks: Iterable["KVCacheBlock"]) -> None:
        with self.condition:
            for b in ordered_blocks:
                pid = self.block_to_page.pop(b.block_id, None)
                if pid is None: continue
                page = self.pages[pid]
                
                if page.is_full:
                    self.full_pages.remove(pid)
                    self.partially_used_pages.add(pid)
                    
                page.free_blocks.add(b.block_id)
                
                if page.is_empty:
                    self.partially_used_pages.remove(pid)
                    self.free_pages.add(pid)
                    
            self.condition.notify()
    
    def get_usage(self) -> int:
        return 1.0 - (self.get_num_free_blocks() / self.num_gpu_blocks)

    def get_cached_block(
        self, *args: Any, **kwargs: Any
    ) -> Optional[list["KVCacheBlock"]]:
        return None

    def cache_full_blocks(self, *args: Any, **kwargs: Any) -> None:
        logger.warning("prefix cache not supported.")
        return

    def touch(self, *args, **kwargs) -> None:
        logger.warning("prefix cache not supported.")
        return

    def reset_prefix_cache(self) -> bool:
        logger.warning("prefix cache not supported.")
        return True

    def take_events(
        self,
    ) -> list["KVCacheEvent"]:
        return []
    
    def __del__(self):
        self.running = False
        with self.condition:
            self.condition.notify_all()
            
        if hasattr(self, 'watermark_thread') and self.watermark_thread.is_alive():
            self.watermark_thread.join()

        if getattr(self, 'tp_size', 0) > 1:
            if hasattr(self, 'pub_socket'):
                self.pub_socket.close()
            if hasattr(self, 'zmq_context'):
                self.zmq_context.term()

        if hasattr(self, 'pages') and self.pages:
            self._execute_unmap(list(self.pages.keys()))