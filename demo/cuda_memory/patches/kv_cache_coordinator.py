import types
from typing import Any

from .patch_base import BasePatch
from ..logger import logger

class KVCacheCoordinatorPatch(BasePatch):
    """Patch KVCacheCoordinator."""

    library = "vllm"
    target_module = "vllm.v1.core.kv_cache_coordinator"
    target_class = "KVCacheCoordinator"
    patch_name = "kv_cache_coordinator"

    def apply(self, coord_mod: types.ModuleType) -> bool:
        KVCacheCoordinator = self._get_target_class(coord_mod)
        if KVCacheCoordinator is None:
            return False

        unpatch = [self.patch_init]

        success = True

        for method in unpatch:
            try:
                success &= method(KVCacheCoordinator)
                if success:
                    self.logger.debug(f"Applied {method.__name__}")
                else:
                    self.logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                self.logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_init(self, KVCacheCoordinator) -> bool:
        """Patch __init__ to use VMMBlockPool instead of BlockPool with updated signature."""
        if self._is_already_patched(KVCacheCoordinator.__init__, "__init__"):
            return True

        def _patched_init(
            self_coord,
            kv_cache_config: Any,
            max_model_len: int,
            use_eagle: bool,
            enable_caching: bool,
            enable_kv_cache_events: bool,
            dcp_world_size: int,
        ):
            from cuda_memory import VMMBlockPool
            from vllm.v1.core.single_type_kv_cache_manager import get_manager_for_kv_cache_spec
            
            self_coord.kv_cache_config = kv_cache_config
            self_coord.max_model_len = max_model_len
            self_coord.enable_caching = enable_caching

            kv_cache_group = kv_cache_config.kv_cache_groups[0]
            block_size = kv_cache_group.kv_cache_spec.block_size
            num_layers = len(kv_cache_group.layer_names)
            layer_bytes = kv_cache_config.kv_cache_tensors[0].size
            block_size_bytes = kv_cache_group.kv_cache_spec.page_size_bytes

            self_coord.block_pool = VMMBlockPool(
                num_gpu_blocks=kv_cache_config.num_blocks,
                block_size=block_size,
                num_layers=num_layers,
                block_size_bytes=block_size_bytes,
                layer_bytes=layer_bytes,
                enable_caching=enable_caching,
                enable_kv_cache_events=enable_kv_cache_events
            )

            self_coord.use_eagle = use_eagle
            self_coord.single_type_managers = tuple(
                get_manager_for_kv_cache_spec(
                    kv_cache_spec=group.kv_cache_spec,
                    block_pool=self_coord.block_pool,
                    kv_cache_group_id=i,
                    dcp_world_size=dcp_world_size,
                ) for i, group in enumerate(self_coord.kv_cache_config.kv_cache_groups)
            )

        self._mark_as_patched(_patched_init, "__init__")
        KVCacheCoordinator.__init__ = _patched_init
        return True