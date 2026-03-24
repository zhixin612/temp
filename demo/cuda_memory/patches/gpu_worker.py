import types
from typing import Any

from .patch_base import BasePatch

class GPUWorkerPatch(BasePatch):
    """Patch GPUWorker."""

    library = "vllm"
    target_module = "vllm.v1.worker.gpu_worker"
    target_class = "Worker"
    patch_name = "gpu_worker"

    def apply(self, gpuw_mod: types.ModuleType) -> bool:
        GPUWorker = self._get_target_class(gpuw_mod)
        if GPUWorker is None:
            return False

        unpatch = [
            self.patch_determine_available_memory,
            self.patch_init_device,
            self.patch_shutdown,
        ]

        success = True
        for method in unpatch:
            try:
                success &= method(GPUWorker)
                if success:
                    self.logger.debug(f"Applied {method.__name__}")
                else:
                    self.logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                self.logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_determine_available_memory(self, GPUWorker) -> bool:
        """Patch determine_available_memory to return total GPU memory."""
        if self._is_already_patched(GPUWorker.determine_available_memory, "determine_available_memory"):
            return True

        def _patched_determine_available_memory(self) -> int:
            import torch
            return torch.cuda.get_device_properties(self.device).total_memory

        self._mark_as_patched(_patched_determine_available_memory, "determine_available_memory")
        GPUWorker.determine_available_memory = _patched_determine_available_memory
        return True

    def patch_init_device(self, GPUWorker) -> bool:
        """Patch init_device to remove init_snapshot logic."""
        if self._is_already_patched(GPUWorker.init_device, "init_device"):
            return True

        def _patched_init_device(self):
            import os
            import gc
            import torch
            from vllm.platforms import current_platform
            from vllm.model_executor.utils import set_random_seed
            from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
            from vllm.v1.worker.gpu_model_runner import GPUModelRunner
            from vllm.v1.utils import report_usage_stats

            if self.device_config.device.type == "cuda":
                os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
                self.device = torch.device(f"cuda:{self.local_rank}")
                current_platform.set_device(self.device)
                current_platform.check_if_supports_dtype(self.model_config.dtype)

                init_worker_distributed_environment(
                    self.vllm_config, self.rank,
                    self.distributed_init_method,
                    self.local_rank,
                    current_platform.dist_backend)

                set_random_seed(self.model_config.seed)
                gc.collect()
                torch.cuda.empty_cache()
            else:
                raise RuntimeError(
                    f"Not support device type: {self.device_config.device}")

            self.model_runner = GPUModelRunner(self.vllm_config, self.device)

            if self.rank == 0:
                report_usage_stats(self.vllm_config)

        self._mark_as_patched(_patched_init_device, "init_device")
        GPUWorker.init_device = _patched_init_device
        return True

    def patch_shutdown(self, GPUWorker) -> bool:
        if self._is_already_patched(GPUWorker.shutdown, "shutdown"):
            return True

        original_shutdown = GPUWorker.shutdown

        def _patched_shutdown(self):
            from cuda_memory import shutdown as cuda_memory_shutdown

            try:
                return original_shutdown(self)
            finally:
                cuda_memory_shutdown()

        self._mark_as_patched(_patched_shutdown, "shutdown")
        GPUWorker.shutdown = _patched_shutdown
        return True
