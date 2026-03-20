import types
from typing import Any

from .patch_base import BasePatch

class DeviceMemoryProfilerPatch(BasePatch):
    """Patch DeviceMemoryProfiler."""

    library = "vllm"
    target_module = "vllm.utils"
    target_class = "DeviceMemoryProfiler"
    patch_name = "device_memory_profiler"

    def apply(self, utils_mod: types.ModuleType) -> bool:
        DeviceMemoryProfiler = self._get_target_class(utils_mod)
        if DeviceMemoryProfiler is None:
            return False

        unpatch = [
            self.patch_current_memory_usage,
            self.patch_exit,
        ]

        success = True
        for method in unpatch:
            try:
                success &= method(DeviceMemoryProfiler)
                if success:
                    self.logger.debug(f"Applied {method.__name__}")
                else:
                    self.logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                self.logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_current_memory_usage(self, DeviceMemoryProfiler) -> bool:
        """Patch current_memory_usage to return 0 and remove gc.collect()."""
        if self._is_already_patched(DeviceMemoryProfiler.current_memory_usage, "current_memory_usage"):
            return True

        def _patched_current_memory_usage(self) -> float:
            return 0.0

        self._mark_as_patched(_patched_current_memory_usage, "current_memory_usage")
        DeviceMemoryProfiler.current_memory_usage = _patched_current_memory_usage
        return True

    def patch_exit(self, DeviceMemoryProfiler) -> bool:
        """Patch __exit__ to remove gc.collect()."""
        if self._is_already_patched(DeviceMemoryProfiler.__exit__, "__exit__"):
            return True

        def _patched_exit(self, exc_type, exc_val, exc_tb):
            self.final_memory = self.current_memory_usage()
            self.consumed_memory = self.final_memory - self.initial_memory

        self._mark_as_patched(_patched_exit, "__exit__")
        DeviceMemoryProfiler.__exit__ = _patched_exit
        return True