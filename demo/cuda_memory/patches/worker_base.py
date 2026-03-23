import types
from typing import Any

from .patch_base import BasePatch

class WorkerWrapperBasePatch(BasePatch):
    """Patch WorkerWrapperBase."""

    library = "vllm"
    target_module = "vllm.worker.worker_base"
    target_class = "WorkerWrapperBase"
    patch_name = "worker_wrapper_base"

    def apply(self, worker_base_mod: types.ModuleType) -> bool:
        WorkerWrapperBase = self._get_target_class(worker_base_mod)
        if WorkerWrapperBase is None:
            return False

        unpatch = [self.patch_init]

        success = True
        for method in unpatch:
            try:
                success &= method(WorkerWrapperBase)
                if success:
                    self.logger.debug(f"Applied {method.__name__}")
                else:
                    self.logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                self.logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_init(self, WorkerWrapperBase) -> bool:
        """Patch __init__ to call cuda_memory.post_init before original __init__"""
        if self._is_already_patched(WorkerWrapperBase.__init__, "__init__"):
            return True

        original_init = WorkerWrapperBase.__init__

        def _patched_init(
            self_wrapper,
            vllm_config,
            rpc_rank: int = 0,
        ):
            from cuda_memory import post_init
            
            tp_size = vllm_config.parallel_config.tensor_parallel_size
            post_init(tp_rank=rpc_rank, tp_size=tp_size, is_worker=True)
            
            original_init(
                self_wrapper,
                vllm_config=vllm_config,
                rpc_rank=rpc_rank,
            )

        self._mark_as_patched(_patched_init, "__init__")
        WorkerWrapperBase.__init__ = _patched_init
        return True