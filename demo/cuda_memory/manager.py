import atexit
from importlib import import_module
import multiprocessing as mp
import os
import queue
import signal
import time
from typing import Any, Dict, Mapping, Optional

try:
    from ._native_libs import load_native_dependencies
    from .config import Config, MemoryManagerDeviceConfig
    _MEMORY_API_MODULE = ".memory_api"
except ImportError:
    import sys
    from pathlib import Path

    CURRENT_DIR = Path(__file__).resolve().parent
    if str(CURRENT_DIR) not in sys.path:
        sys.path.insert(0, str(CURRENT_DIR))

    from _native_libs import load_native_dependencies
    from config import Config, MemoryManagerDeviceConfig

    _MEMORY_API_MODULE = "memory_api"

_STARTUP_TIMEOUT_SECONDS = 600.0
_SHUTDOWN_TIMEOUT_SECONDS = 10.0


def _import_memory_api():
    load_native_dependencies()
    if _MEMORY_API_MODULE.startswith("."):
        return import_module(_MEMORY_API_MODULE, package=__package__)
    return import_module(_MEMORY_API_MODULE)


def _device_manager_process(
    device_config: MemoryManagerDeviceConfig,
    status_queue,
    stop_event,
):
    native_manager = None
    stop_requested = False
    previous_handlers: Dict[int, Any] = {}

    def _handle_signal(signum, frame):
        del signum, frame
        nonlocal stop_requested
        stop_requested = True
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_signal)

    try:
        memory_api = _import_memory_api()
        native_manager = memory_api._NativeMemoryManager(
            device_id=device_config.device_id,
            memory_usage=device_config.memory_usage,
            page_size=device_config.page_size or Config.get("page_size"),
        )
        stats = dict(native_manager.get_stats())
        stats["pid"] = os.getpid()
        status_queue.put(
            {
                "event": "started",
                "device_id": device_config.device_id,
                "stats": stats,
            }
        )

        while not stop_requested and not stop_event.is_set():
            time.sleep(1.0)
    except Exception as exc:
        status_queue.put(
            {
                "event": "error",
                "device_id": device_config.device_id,
                "error": str(exc),
            }
        )
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        if native_manager is not None:
            native_manager.shutdown()


class MemoryManager:
    def __init__(
        self,
        config: Optional[Mapping[int, Any]] = None,
        auto_start: bool = False,
    ):
        self._ctx = mp.get_context("spawn")
        self._device_configs = self._normalize_configs(config)
        self._processes: Dict[int, Any] = {}
        self._stop_events: Dict[int, Any] = {}
        self._status_queues: Dict[int, Any] = {}
        self._stats: Dict[int, Dict[str, Any]] = {}
        atexit.register(self.shutdown)

        if auto_start:
            self.start()

    @classmethod
    def from_config(cls, auto_start: bool = False) -> "MemoryManager":
        return cls(config=Config.get_manager_device_configs(), auto_start=auto_start)

    @property
    def device_configs(self) -> Dict[int, MemoryManagerDeviceConfig]:
        return dict(self._device_configs)

    def start(self) -> "MemoryManager":
        pending_processes: Dict[int, Dict[str, Any]] = {}
        started_this_call = []

        for device_id, device_config in self._device_configs.items():
            if not device_config.enabled:
                self.shutdown_device(device_id)
                continue

            process = self._processes.get(device_id)
            if process is not None and process.is_alive():
                continue

            self.shutdown_device(device_id)

            stop_event = self._ctx.Event()
            status_queue = self._ctx.Queue()
            process = self._ctx.Process(
                target=_device_manager_process,
                args=(device_config, status_queue, stop_event),
                name=f"cuda-memory-manager-gpu{device_id}",
                daemon=True,
            )
            process.start()

            pending_processes[device_id] = {
                "process": process,
                "stop_event": stop_event,
                "status_queue": status_queue,
            }

        try:
            for device_id, pending in pending_processes.items():
                process = pending["process"]
                status_queue = pending["status_queue"]
                startup_message = self._wait_for_startup(
                    device_id=device_id,
                    process=process,
                    status_queue=status_queue,
                )

                if startup_message.get("event") != "started":
                    error = startup_message.get("error", "unknown startup error")
                    raise RuntimeError(
                        f"Failed to start memory manager on GPU {device_id}: {error}"
                    )

                self._processes[device_id] = process
                self._stop_events[device_id] = pending["stop_event"]
                self._status_queues[device_id] = status_queue
                self._stats[device_id] = dict(startup_message["stats"])
                started_this_call.append(device_id)
        except Exception:
            for device_id, pending in pending_processes.items():
                if device_id in started_this_call:
                    continue
                self._cleanup_pending_process(
                    process=pending["process"],
                    stop_event=pending["stop_event"],
                    status_queue=pending["status_queue"],
                )

            for device_id in started_this_call:
                self.shutdown_device(device_id)
            raise

        return self

    def restart(self, config: Optional[Mapping[int, Any]] = None) -> "MemoryManager":
        if config is not None:
            self._device_configs = self._normalize_configs(config)
        self.shutdown()
        return self.start()

    def shutdown_device(self, device_id: int):
        process = self._processes.pop(device_id, None)
        stop_event = self._stop_events.pop(device_id, None)
        status_queue = self._status_queues.pop(device_id, None)
        self._stats.pop(device_id, None)

        if stop_event is not None:
            stop_event.set()

        if process is not None:
            process.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            if process.is_alive():
                process.terminate()
                process.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            if process.is_alive():
                process.kill()
                process.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            close_process = getattr(process, "close", None)
            if not process.is_alive() and callable(close_process):
                close_process()

        if status_queue is not None:
            status_queue.close()
            status_queue.join_thread()

    def shutdown(self):
        for device_id in list(self._processes.keys()):
            self.shutdown_device(device_id)

    def is_running(self, device_id: Optional[int] = None) -> bool:
        self._prune_dead_processes()
        if device_id is None:
            return any(process.is_alive() for process in self._processes.values())
        process = self._processes.get(device_id)
        return bool(process and process.is_alive())

    def get_stats(self) -> Dict[int, Dict[str, Any]]:
        self._prune_dead_processes()
        stats: Dict[int, Dict[str, Any]] = {}
        for device_id, process in self._processes.items():
            current = dict(self._stats.get(device_id, {}))
            current["is_running"] = process.is_alive()
            current["pid"] = process.pid
            stats[device_id] = current
        return stats

    def _wait_for_startup(self, device_id: int, process, status_queue) -> Dict[str, Any]:
        deadline = time.monotonic() + _STARTUP_TIMEOUT_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out while starting memory manager on GPU {device_id}."
                )
            try:
                return status_queue.get(timeout=min(1.0, remaining))
            except queue.Empty:
                if not process.is_alive():
                    raise RuntimeError(
                        f"Memory manager subprocess for GPU {device_id} exited before reporting startup status."
                    )

    def _prune_dead_processes(self):
        for device_id, process in list(self._processes.items()):
            if process.is_alive():
                continue

            close_process = getattr(process, "close", None)
            if callable(close_process):
                close_process()

            status_queue = self._status_queues.pop(device_id, None)
            if status_queue is not None:
                status_queue.close()
                status_queue.join_thread()

            self._processes.pop(device_id, None)
            self._stop_events.pop(device_id, None)
            self._stats.pop(device_id, None)

    def _cleanup_pending_process(self, process, stop_event, status_queue):
        stop_event.set()
        if process.is_alive():
            process.join(timeout=1.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        if process.is_alive():
            process.kill()
            process.join(timeout=1.0)
        close_process = getattr(process, "close", None)
        if not process.is_alive() and callable(close_process):
            close_process()
        status_queue.close()
        status_queue.join_thread()

    @staticmethod
    def _normalize_configs(
        config: Optional[Mapping[int, Any]],
    ) -> Dict[int, MemoryManagerDeviceConfig]:
        if config is None:
            return Config.get_manager_device_configs()

        normalized: Dict[int, MemoryManagerDeviceConfig] = {}
        default_page_size = Config.get("page_size", 2 * 1024 * 1024)

        for raw_device_id, raw_config in config.items():
            device_id = int(raw_device_id)
            if isinstance(raw_config, MemoryManagerDeviceConfig):
                normalized[device_id] = MemoryManagerDeviceConfig(
                    device_id=device_id,
                    enabled=raw_config.enabled,
                    memory_usage=raw_config.memory_usage,
                    page_size=raw_config.page_size or default_page_size,
                )
                continue

            cfg = dict(raw_config)
            normalized[device_id] = MemoryManagerDeviceConfig(
                device_id=device_id,
                enabled=cfg.get("enabled", True),
                memory_usage=cfg.get("memory_usage", 0.95),
                page_size=cfg.get("page_size", default_page_size),
            )

        return dict(sorted(normalized.items()))


_manager_instance: Optional[MemoryManager] = None


def get_memory_manager(auto_start: bool = False) -> MemoryManager:
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = MemoryManager.from_config(auto_start=auto_start)
    elif auto_start and not _manager_instance.is_running():
        _manager_instance.start()
    return _manager_instance


def start_memory_manager(config: Optional[Mapping[int, Any]] = None) -> MemoryManager:
    manager = get_memory_manager(auto_start=False)
    if config is not None:
        manager.restart(config=config)
        return manager
    return manager.start()


def shutdown_memory_manager():
    global _manager_instance
    if _manager_instance is None:
        return
    _manager_instance.shutdown()
    _manager_instance = None


def main() -> int:
    manager = MemoryManager.from_config(auto_start=False)
    previous_handlers: Dict[int, Any] = {}

    def _handle_signal(signum, frame):
        del signum, frame
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_signal)

    try:
        manager.start()

        stats = manager.get_stats()
        if not stats:
            print("[MemoryManager] No enabled devices in Config.manager_devices.")
            return 0

        started_devices = ", ".join(
            f"GPU {device_id} (pid={stat['pid']}, usage={stat['memory_usage']:.2f}, pages={stat['total_pages']})"
            for device_id, stat in sorted(stats.items())
        )
        print(f"[MemoryManager] Started: {started_devices}")
        print("[MemoryManager] Running. Press Ctrl+C to stop.")

        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        manager.shutdown()

    print("[MemoryManager] Stopped.")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
