import threading
import json
import zmq
import math
import os
import time
import uuid
from dataclasses import dataclass, field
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


@dataclass
class _PendingBroadcast:
    expected: int
    received: int = 0
    errors: List[dict] = field(default_factory=list)
    event: threading.Event = field(default_factory=threading.Event)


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
        self.broadcast_timeout_s = Config.get("broadcast_timeout_s", 30.0)
        self.subscriber_sync_timeout_s = Config.get("subscriber_sync_timeout_s", 30.0)
        self.pending_broadcasts: Dict[str, _PendingBroadcast] = {}
        self.pending_broadcasts_lock = threading.Lock()
        self.ack_thread = None
        self.background_error: Optional[BaseException] = None

        if self.tp_size > 1:
            self.zmq_context = zmq.Context()
            self.pub_socket = self.zmq_context.socket(zmq.XPUB)
            self.pub_socket.setsockopt(zmq.LINGER, 0)
            self.pub_socket.setsockopt(zmq.XPUB_VERBOSE, 1)
            ipc_path = f"ipc:///tmp/vmm_pool_{os.getpid()}.sock"
            self.pub_socket.bind(ipc_path)
            self.ack_socket = self.zmq_context.socket(zmq.PULL)
            self.ack_socket.setsockopt(zmq.LINGER, 0)
            ack_ipc_path = f"ipc:///tmp/vmm_pool_ack_{os.getpid()}.sock"
            self.ack_socket.bind(ack_ipc_path)
            Config.set("broadcast_url", ipc_path)
            Config.set("broadcast_ack_url", ack_ipc_path)
            self.ack_thread = threading.Thread(target=self._ack_listener_loop, daemon=True)
            self.ack_thread.start()
            self._wait_for_subscribers()

        self.watermark_thread = threading.Thread(target=self._watermark_loop, daemon=True)
        self.watermark_thread.start()

    def _wait_for_subscribers(self):
        connected = 0
        deadline = time.monotonic() + self.subscriber_sync_timeout_s

        while connected < self.tp_size:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                raise TimeoutError(
                    f"Timed out waiting for TP worker subscriptions "
                    f"({connected}/{self.tp_size})"
                )

            poll_timeout_ms = max(1, int(remaining_s * 1000))
            events = self.pub_socket.poll(timeout=poll_timeout_ms, flags=zmq.POLLIN)
            if not events:
                raise TimeoutError(
                    f"Timed out waiting for TP worker subscriptions "
                    f"({connected}/{self.tp_size})"
                )

            msg = self.pub_socket.recv()
            if not msg:
                continue

            # XPUB emits b"\x01" + topic for subscribe, b"\x00" + topic for unsubscribe.
            if msg[0] == 1:
                connected += 1
                logger.info(
                    "TP worker subscription ready: %s/%s",
                    connected,
                    self.tp_size,
                )

    def _ack_listener_loop(self):
        while self.running:
            try:
                ack = json.loads(self.ack_socket.recv_string())
            except zmq.ZMQError as e:
                if not self.running:
                    break
                logger.error(f"ACK listener socket error: {e}")
                continue
            except Exception as e:
                if self.running:
                    logger.error(f"ACK listener decode error: {e}")
                continue

            op_id = ack.get("op_id")
            if not op_id:
                logger.warning(f"Received ACK without op_id: {ack}")
                continue

            with self.pending_broadcasts_lock:
                pending = self.pending_broadcasts.get(op_id)
                if pending is None:
                    logger.warning(f"Received ACK for unknown op_id={op_id}: {ack}")
                    continue

                pending.received += 1
                if ack.get("status") != "OK":
                    pending.errors.append(ack)
                    pending.event.set()
                if pending.received >= pending.expected:
                    pending.event.set()

    def _broadcast(self, msg: dict, wait_for_ack: bool = True):
        op_id = msg.get("op_id", uuid.uuid4().hex)
        payload = dict(msg)
        payload["op_id"] = op_id

        pending: Optional[_PendingBroadcast] = None
        if wait_for_ack:
            pending = _PendingBroadcast(expected=self.tp_size)
            with self.pending_broadcasts_lock:
                self.pending_broadcasts[op_id] = pending

        try:
            self.pub_socket.send_string(json.dumps(payload))

            if not wait_for_ack or pending is None:
                return

            if not pending.event.wait(timeout=self.broadcast_timeout_s):
                raise TimeoutError(
                    f"Timed out waiting for {payload.get('cmd')} ACKs "
                    f"({pending.received}/{pending.expected})"
                )

            if pending.errors:
                first_error = pending.errors[0]
                raise RuntimeError(
                    f"Worker failed to process {payload.get('cmd')} broadcast: "
                    f"{first_error.get('error', first_error)}"
                )
        finally:
            if wait_for_ack:
                with self.pending_broadcasts_lock:
                    self.pending_broadcasts.pop(op_id, None)

    def _set_background_error(self, error: BaseException):
        logger.error(f"Block pool background task failed: {error}")
        with self.condition:
            if self.background_error is None:
                self.background_error = error
            self.running = False
            self.condition.notify_all()

    def _raise_if_background_error(self):
        if self.background_error is not None:
            raise RuntimeError("Block pool synchronization failed") from self.background_error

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
            try:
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
            except Exception as e:
                self._set_background_error(e)
                break

    def get_num_free_blocks(self) -> int:
        return sum(len(self.pages[p].free_blocks) for p in self.partially_used_pages) + len(self.free_pages) * self.blocks_per_page

    def get_new_blocks(self, num_blocks: int) -> list["KVCacheBlock"]:
        res = []
        with self.condition:
            while len(res) < num_blocks:
                self._raise_if_background_error()
                if self.get_num_free_blocks() == 0:
                    self.condition.notify()
                    self.condition.wait()
                    self._raise_if_background_error()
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
            self._raise_if_background_error()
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
            if hasattr(self, 'ack_socket'):
                self.ack_socket.close()
            if hasattr(self, 'pub_socket'):
                self.pub_socket.close()
            if hasattr(self, 'zmq_context'):
                self.zmq_context.term()
            if hasattr(self, 'ack_thread') and self.ack_thread is not None and self.ack_thread.is_alive():
                self.ack_thread.join(timeout=1)

        if getattr(self, 'tp_size', 0) <= 1 and hasattr(self, 'pages') and self.pages:
            self._execute_unmap(list(self.pages.keys()))
