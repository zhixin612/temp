import atexit
import os
import threading
import zmq
import json

import torch
from typing import List, Optional, Dict, Any

from .config import Config
from ._native_libs import load_native_dependencies

load_native_dependencies()
from . import memory_api
from .logger import logger

class Allocator:
    _instance_count = 0
    _init_info: Optional[Dict[str, Any]] = None
    
    def __init__(
        self,
        worker_id: Optional[str] = None,
        page_size: int = Config.get("page_size"),
        device_id: Optional[int] = None,
        virtual_size: int = Config.get("virtual_size"),
    ):
        Allocator._instance_count += 1
        
        self._init_config = {
            "worker_id": worker_id,
            "page_size": page_size,
            "base_device": device_id,
            "virtual_size": virtual_size,
            "pid": os.getpid(),
        }
        
        self.offset_to_handle_id: Dict[int, int] = {}
        self.zmq_context = None
        self.sub_socket = None
        self.push_socket = None
        self.listen_thread = None
        self.listener_running = False
        self.native_initialized = False
        self._post_init_signature = None
        atexit.register(self.shutdown)
        
    def post_init(
            self, 
            tp_rank: int,
            tp_size: int,
            is_worker: bool = False,
    ):
        self._init_config["tp_size"] = tp_size
        self._init_config["tp_rank"] = tp_rank
        self._init_config["is_worker"] = is_worker
        self._init_config["logical_device_id"] = tp_rank
        self._init_config["device_id"] = self._init_config["base_device"] + tp_rank
        
        master_pid = os.getppid() if is_worker else os.getpid()
        if tp_size > 1 and is_worker:
            Config.set("master_pid", master_pid)
            
        logger.info(f"[Allocator] Initializing with config: {self._init_config}")

        if (tp_size > 1 and not is_worker) or (tp_size == 1 and is_worker):
            return

        init_signature = (
            self._init_config["worker_id"],
            self._init_config["page_size"],
            self._init_config["device_id"],
            self._init_config["logical_device_id"],
            self._init_config["virtual_size"],
            tp_rank,
            tp_size,
            is_worker,
        )

        if self.native_initialized and self._post_init_signature == init_signature:
            logger.info("[Allocator] Reusing existing native allocator state.")
            return

        if self.native_initialized:
            logger.warning("[Allocator] Reinitializing allocator with a new config; shutting down old state first.")
            self.shutdown()

        logger.info("start to init allocator")
        memory_api.init_allocator(
            worker_id=self._init_config["worker_id"],
            page_size=self._init_config["page_size"],
            device_id=self._init_config["device_id"],
            logical_device_id=self._init_config["logical_device_id"],
            virtual_size=self._init_config["virtual_size"],
        )
        
        print("[VMM Allocator] Swapping PyTorch CUDA allocator...")
        torch.cuda.memory.change_current_allocator(self.get_pytorch_allocator())
        print("[VMM Allocator] Success!")
        
        Allocator._init_info = self._init_config.copy()
        self.native_initialized = True
        self._post_init_signature = init_signature

        if tp_size > 1:
            self._start_zmq_listener(master_pid)

    def _start_zmq_listener(self, master_pid: int):
        if self.listener_running:
            return

        self.zmq_context = zmq.Context()
        self.sub_socket = self.zmq_context.socket(zmq.SUB)
        self.sub_socket.setsockopt(zmq.LINGER, 0)
        self.sub_socket.setsockopt(zmq.RCVTIMEO, 1000)
        ipc_path = f"ipc:///tmp/vmm_pool_{master_pid}.sock"
        self.sub_socket.connect(ipc_path)
        self.sub_socket.setsockopt_string(zmq.SUBSCRIBE, "")

        self.push_socket = self.zmq_context.socket(zmq.PUSH)
        self.push_socket.setsockopt(zmq.LINGER, 0)
        self.push_socket.setsockopt(zmq.SNDTIMEO, 1000)
        ack_ipc_path = f"ipc:///tmp/vmm_pool_ack_{master_pid}.sock"
        self.push_socket.connect(ack_ipc_path)
        
        self.listener_running = True
        self.listen_thread = threading.Thread(target=self._zmq_listener_loop, daemon=True)
        self.listen_thread.start()
        logger.info(f"[Allocator] ZMQ listener started on {ipc_path}, ACK channel {ack_ipc_path}")

    def _send_ack(self, op_id: Optional[str], cmd: Optional[str], status: str, error: Optional[str] = None):
        if self.push_socket is None or not op_id:
            return

        payload = {
            "op_id": op_id,
            "cmd": cmd,
            "status": status,
            "worker_id": self._init_config.get("worker_id"),
            "rank": self._init_config.get("tp_rank"),
            "pid": os.getpid(),
        }
        if error is not None:
            payload["error"] = error
        try:
            self.push_socket.send_string(json.dumps(payload))
        except Exception as e:
            if self.listener_running:
                logger.error(f"[Allocator] Failed to send ACK for op_id={op_id}: {e}")

    def _zmq_listener_loop(self):
        while self.listener_running:
            cmd = None
            op_id = None
            try:
                msg_str = self.sub_socket.recv_string()
                msg = json.loads(msg_str)
                cmd = msg.get("cmd")
                op_id = msg.get("op_id")
                offsets = msg.get("offsets", [])

                if not offsets:
                    self._send_ack(op_id, cmd, "OK")
                    continue

                if cmd == "MAP":
                    handles_info = self.get_ids_and_handles(len(offsets))
                    handle_vals = []
                    for offset, (h_id, h_val) in zip(offsets, handles_info):
                        self.offset_to_handle_id[offset] = h_id
                        handle_vals.append(h_val)
                    self.map_physical_handle(offsets, handle_vals)
                        
                elif cmd == "UNMAP":
                    ids_to_release = []
                    for offset in offsets:
                        self.unmap_physical_handle(offset)
                        if offset in self.offset_to_handle_id:
                            ids_to_release.append(self.offset_to_handle_id.pop(offset))
                    
                    if ids_to_release:
                        self.release_handles_by_ids(ids_to_release)
                else:
                    raise ValueError(f"Unknown command: {cmd}")

                self._send_ack(op_id, cmd, "OK")
            except zmq.Again:
                continue
            except Exception as e:
                if not self.listener_running:
                    break
                logger.error(f"[Allocator] ZMQ listener error: {e}")
                self._send_ack(
                    op_id,
                    cmd,
                    "ERROR",
                    str(e),
                )

    def shutdown(self):
        self.listener_running = False

        if self.sub_socket is not None:
            try:
                self.sub_socket.close(linger=0)
            except Exception:
                pass
            self.sub_socket = None

        if self.push_socket is not None:
            try:
                self.push_socket.close(linger=0)
            except Exception:
                pass
            self.push_socket = None

        if self.zmq_context is not None:
            try:
                self.zmq_context.term()
            except Exception:
                pass
            self.zmq_context = None

        if self.listen_thread is not None and self.listen_thread.is_alive():
            self.listen_thread.join()
        self.listen_thread = None

        self.offset_to_handle_id.clear()

        if self.native_initialized:
            try:
                memory_api.release_allocator()
            finally:
                self.native_initialized = False
                self._post_init_signature = None
    
    @classmethod
    def get_init_info(cls) -> Optional[Dict[str, Any]]:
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

    def get_tp_size(self) -> int:
        return self._init_config["tp_size"]
    
    def is_worker(self) -> bool:
        return self._init_config["is_worker"]

    def reserve_kv_virtual_memory(
        self, 
        size: int,
        itemsize: int,
        num_layers: int,
        blocks_dim_idx: int
    ) -> int:
        return memory_api.reserve_kv_virtual_memory(
            size,
            itemsize,
            num_layers,
            blocks_dim_idx,
        )

    def map_physical_handle(self, v_addr_offsets: List[int], handles: List[int]):
        memory_api.map_physical_handles(v_addr_offsets, handles)

    def unmap_physical_handle(self, v_addr_offset: int):
        memory_api.unmap_physical_handle(v_addr_offset)

    def get_ids_and_handles(self, count: int):
        return memory_api.get_ids_and_handles(count)

    def release_handles_by_ids(self, ids: list[int]):
        return memory_api.release_handles_by_ids(ids)

    def release_handles(self, count: int):
        memory_api.release_handles(count)

    def request_handle_and_map(self, count):
        return memory_api.request_memory_and_map(count)
    
