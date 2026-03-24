import types
from typing import Callable, Optional

from .patch_base import BasePatch
from ..logger import logger

class EngineCorePatch(BasePatch):
    """Patch EngineCore."""

    library = "vllm"
    target_module = "vllm.v1.engine.core"
    target_class = "EngineCore"
    patch_name = "engine_core"

    def apply(self, core_mod: types.ModuleType) -> bool:
        EngineCore = self._get_target_class(core_mod)
        if EngineCore is None:
            return False

        unpatch = [self.patch_init, self.patch_shutdown]

        success = True

        for method in unpatch:
            try:
                success &= method(EngineCore)
                if success:
                    self.logger.debug(f"Applied {method.__name__}")
                else:
                    self.logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                self.logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_init(self, EngineCore) -> bool:
        """Patch __init__ to call cuda_memory.post_init before original __init__"""
        if self._is_already_patched(EngineCore.__init__, "__init__"):
            return True

        original_init = EngineCore.__init__

        def _patched_init(
            self_engine,
            vllm_config,
            executor_class: type,
            log_stats: bool,
            executor_fail_callback: Optional[Callable] = None
        ):
            from cuda_memory import post_init
            
            tp_size = vllm_config.parallel_config.tensor_parallel_size
            post_init(tp_rank=0, tp_size=tp_size, is_worker=False)
            
            original_init(
                self_engine,
                vllm_config=vllm_config,
                executor_class=executor_class,
                log_stats=log_stats,
                executor_fail_callback=executor_fail_callback
            )

        self._mark_as_patched(_patched_init, "__init__")
        EngineCore.__init__ = _patched_init
        return True

    def patch_shutdown(self, EngineCore) -> bool:
        if self._is_already_patched(EngineCore.shutdown, "shutdown"):
            return True

        original_shutdown = EngineCore.shutdown

        def _patched_shutdown(self_engine):
            from cuda_memory import shutdown as cuda_memory_shutdown

            try:
                return original_shutdown(self_engine)
            finally:
                cuda_memory_shutdown()

        self._mark_as_patched(_patched_shutdown, "shutdown")
        EngineCore.shutdown = _patched_shutdown
        return True
