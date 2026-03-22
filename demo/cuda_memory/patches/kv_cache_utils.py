import types
from typing import Any
from ..logger import logger

from .patch_base import BasePatch

class KVCacheUtilsPatch(BasePatch):
    """Patch get_kv_cache_config_from_groups in vllm.v1.kv_cache_utils."""

    library = "vllm"
    target_module = "vllm.v1.core.kv_cache_utils"
    target_class = None  # 模块级函数，没有目标类
    patch_name = "kv_cache_utils"

    def apply(self, kv_utils_mod: types.ModuleType) -> bool:
        if kv_utils_mod is None:
            return False

        unpatch = [
            self.patch_get_kv_cache_config_from_groups,
        ]

        success = True
        for method in unpatch:
            try:
                success &= method(kv_utils_mod)
                if success:
                    logger.debug(f"Applied {method.__name__}")
                else:
                    logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_get_kv_cache_config_from_groups(self, kv_utils_mod) -> bool:
        if self._is_already_patched(kv_utils_mod.get_kv_cache_config_from_groups, "get_kv_cache_config_from_groups"):
            return True

        def _patched_get_kv_cache_config_from_groups(
            vllm_config: Any,
            kv_cache_groups: list,
            kv_cache_specs: dict,
            available_memory: int
        ):
            from vllm.v1.kv_cache_interface import (
                KVCacheConfig,
                KVCacheTensor,
            )
            from vllm.v1.core.kv_cache_utils import (
                may_override_num_blocks, 
                get_max_concurrency_for_kv_cache_config,
                get_uniform_page_size
            )

            if len(kv_cache_groups) == 0:
                return KVCacheConfig(
                    num_blocks=1,
                    kv_cache_tensors=[],
                    kv_cache_groups=kv_cache_groups,
                )

            # 放行单一 group 的标准情况 (涵盖 FullAttentionSpec 等标准 MHA/GQA)
            if len(kv_cache_groups) != 1:
                raise NotImplementedError("Only standard uniform MHA/GQA (single group) is supported in this patch.")

            group = kv_cache_groups[0]
            num_layers = len(group.layer_names)
            align_size = 2 * 1024 * 1024  # 2MB
            
            # 1. 拆分到单层单 K/V 并向下圆整到 2MB
            mem_per_layer_k_or_v = available_memory // num_layers // 2
            aligned_mem_per_layer_k_or_v = (mem_per_layer_k_or_v // align_size) * align_size
            
            # 2. 还原为单层可用总显存 (K + V)
            aligned_total_memory_per_layer = aligned_mem_per_layer_k_or_v * 2
            
            # 3. 提取通用的 page_size_bytes
            page_size_bytes = get_uniform_page_size(kv_cache_specs)
            from cuda_memory import set_block_size_bytes
            set_block_size_bytes(page_size_bytes)
            
            num_blocks = aligned_total_memory_per_layer // page_size_bytes
            num_blocks = may_override_num_blocks(vllm_config, num_blocks)
            
            kv_cache_tensors = [
                KVCacheTensor(size=page_size_bytes * num_blocks, shared_by=[layer_name])
                for layer_name in group.layer_names
            ]

            kv_cache_config = KVCacheConfig(
                num_blocks=num_blocks,
                kv_cache_tensors=kv_cache_tensors,
                kv_cache_groups=kv_cache_groups,
            )

            min_block_size = group.kv_cache_spec.block_size
            num_tokens = num_blocks * min_block_size

            if vllm_config.parallel_config.decode_context_parallel_size > 1:
                num_tokens *= vllm_config.parallel_config.decode_context_parallel_size
                logger.info(
                    "Multiplying the GPU KV cache size by the dcp_world_size %d.",
                    vllm_config.parallel_config.decode_context_parallel_size)
            
            logger.info("GPU KV cache size: %s tokens", f"{num_tokens:,}")
            max_concurrency = get_max_concurrency_for_kv_cache_config(vllm_config, kv_cache_config)
            logger.info("Maximum concurrency for %s tokens per request: %.2fx",
                        f"{vllm_config.model_config.max_model_len:,}", max_concurrency)
            
            return kv_cache_config

        self._mark_as_patched(_patched_get_kv_cache_config_from_groups, "get_kv_cache_config_from_groups")
        kv_utils_mod.get_kv_cache_config_from_groups = _patched_get_kv_cache_config_from_groups
        return True