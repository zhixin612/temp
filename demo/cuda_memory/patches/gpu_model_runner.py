import types
from typing import Any, List

from .patch_base import BasePatch
from ..logger import logger

class GPUModelRunnerPatch(BasePatch):
    """Patch GPUModelRunner."""

    library = "vllm"
    target_module = "vllm.v1.worker.gpu_model_runner"
    target_class = "GPUModelRunner"
    patch_name = "gpu_model_runner"

    def apply(self, gpumr_mod: types.ModuleType) -> bool:
        GPUModelRunner = self._get_target_class(gpumr_mod)
        if GPUModelRunner is None:
            return False

        unpatch = [
            self.patch_load_model,
            self.patch_allocate_kv_cache_tensors,
            self.patch_reshape_kv_cache_tensors,
        ]

        success = True

        for method in unpatch:
            try:
                success &= method(GPUModelRunner)
                if success:
                    self.logger.debug(f"Applied {method.__name__}")
                else:
                    self.logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                self.logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_load_model(self, GPUModelRunner) -> bool:
        """Patch load_model to use static parameter calculation instead of DeviceMemoryProfiler"""
        if self._is_already_patched(GPUModelRunner.load_model, "load_model"):
            return True

        def _patched_load_model(self, eep_scale_up: bool = False) -> None:
            import time
            import torch
            from vllm.compilation.counter import compilation_counter
            from vllm.utils import supports_dynamo
            from vllm.v1.worker.gpu_ubatch_wrapper import UBatchWrapper

            from vllm.model_executor.model_loader import get_model_loader
            from vllm.distributed.parallel_state import get_ep_group
            from vllm.config import (CompilationLevel, CUDAGraphMode)
            from vllm.compilation.cuda_graph import CUDAGraphWrapper
            from vllm.distributed.eplb.eplb_state import EplbState
            from vllm.model_executor.models.interfaces import (
                                                   is_mixture_of_experts,
                                                   supports_eagle3,
                                                   supports_multimodal_pruning)
            from vllm.distributed.parallel_state import (
                prepare_communication_buffer_for_model)

            logger.info("Starting to load model %s...", self.model_config.model)
            
            if eep_scale_up:
                num_local_physical_experts = torch.empty(1,
                                                         dtype=torch.int32,
                                                         device="cpu")
                torch.distributed.broadcast(num_local_physical_experts,
                                            group=get_ep_group().cpu_group,
                                            group_src=0)
                num_local_physical_experts = int(num_local_physical_experts.item())
                new_ep_size = get_ep_group().world_size
                global_expert_load, old_global_expert_indices = (
                    EplbState.recv_state())
                num_logical_experts = global_expert_load.shape[1]
                self.parallel_config.eplb_config.num_redundant_experts = (
                    num_local_physical_experts * new_ep_size - num_logical_experts)
                assert old_global_expert_indices.shape[
                    1] % num_local_physical_experts == 0
                old_ep_size = old_global_expert_indices.shape[
                    1] // num_local_physical_experts
                rank_mapping = {
                    old_ep_rank: old_ep_rank
                    for old_ep_rank in range(old_ep_size)
                }
            else:
                global_expert_load = None
                old_global_expert_indices = None
                rank_mapping = None

            time_before_load = time.perf_counter()
            model_loader = get_model_loader(self.load_config)
            logger.info("Loading model from scratch...")
            self.model = model_loader.load_model(
                vllm_config=self.vllm_config, model_config=self.model_config)
            
            if self.lora_config:
                self.model = self.load_lora_model(self.model, self.vllm_config,
                                                  self.device)
            if hasattr(self, "drafter"):
                logger.info("Loading drafter model...")
                self.drafter.load_model(self.model)
                
            if self.use_aux_hidden_state_outputs:
                if supports_eagle3(self.model):
                    self.model.set_aux_hidden_state_layers(
                        self.model.get_eagle3_aux_hidden_state_layers())
                else:
                    raise RuntimeError(
                        "Model does not support EAGLE3 interface but "
                        "aux_hidden_state_outputs was requested")
            time_after_load = time.perf_counter()

            def get_model_memory_bytes(module) -> int:
                if not hasattr(module, "parameters"):
                    return 0
                mem = sum(p.numel() * p.element_size() for p in module.parameters())
                mem += sum(b.numel() * b.element_size() for b in module.buffers())
                return mem

            self.model_memory_usage = get_model_memory_bytes(self.model)
            if hasattr(self, "drafter"):
                self.model_memory_usage += get_model_memory_bytes(self.drafter)

            GiB_bytes_val = 1024 ** 3
            logger.info("Model loading took %.4f GiB and %.6f seconds",
                        self.model_memory_usage / GiB_bytes_val,
                        time_after_load - time_before_load)
            
            prepare_communication_buffer_for_model(self.model)

            self.is_multimodal_pruning_enabled = (supports_multimodal_pruning(
                self.model) and self.model_config.multimodal_config.
                                                  is_multimodal_pruning_enabled())

            if is_mixture_of_experts(
                    self.model) and self.parallel_config.enable_eplb:
                logger.info("EPLB is enabled for model %s.",
                            self.model_config.model)
                self.eplb_state = EplbState.build(
                    self.model,
                    self.device,
                    self.parallel_config,
                    global_expert_load,
                    old_global_expert_indices,
                    rank_mapping,
                )

            if (
                self.vllm_config.compilation_config.level == \
                    CompilationLevel.DYNAMO_AS_IS and supports_dynamo()
            ):
                backend = self.vllm_config.compilation_config.init_backend(
                    self.vllm_config)
                compilation_counter.dynamo_as_is_count += 1
                self.model.compile(fullgraph=True, backend=backend)
                return

            if self.compilation_config.cudagraph_mode.has_full_cudagraphs() \
                and not self.parallel_config.enable_dbo:
                self.model = CUDAGraphWrapper(self.model,
                                              self.vllm_config,
                                              runtime_mode=CUDAGraphMode.FULL)
            elif self.parallel_config.enable_dbo:
                if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
                    self.model = UBatchWrapper(self.model, self.vllm_config,
                                               CUDAGraphMode.FULL, self.device)
                else:
                    self.model = UBatchWrapper(self.model, self.vllm_config,
                                               CUDAGraphMode.NONE, self.device)

        self._mark_as_patched(_patched_load_model, "load_model")
        GPUModelRunner.load_model = _patched_load_model
        return True

    def patch_allocate_kv_cache_tensors(self, GPUModelRunner) -> bool:
        """Patch _allocate_kv_cache_tensors."""
        if self._is_already_patched(GPUModelRunner._allocate_kv_cache_tensors, "_allocate_kv_cache_tensors"):
            return True

        def _patched_allocate_kv_cache_tensors(self_runner, kv_cache_config: Any) -> dict:
            import torch
            import cuda_memory
            from vllm.v1.kv_cache_interface import FullAttentionSpec
            
            if len(kv_cache_config.kv_cache_groups) > 1:
                raise NotImplementedError(
                    "Hybrid models with more than one KV cache type are not supported yet."
                )

            kv_cache_group = kv_cache_config.kv_cache_groups[0]
            kv_cache_spec = kv_cache_group.kv_cache_spec
            
            if not isinstance(kv_cache_spec, FullAttentionSpec):
                raise ValueError("only supports FullAttentionSpec layers")

            for layer_name in kv_cache_group.layer_names:
                if layer_name in self_runner.runner_only_attn_layers:
                    raise NotImplementedError(
                        f"Runner-only attention layer {layer_name} is not supported."
                    )

            layer_to_tensor_cfg = {}
            for tensor_cfg in kv_cache_config.kv_cache_tensors:
                for ln in tensor_cfg.shared_by:
                    layer_to_tensor_cfg[ln] = tensor_cfg

            first_layer_name = kv_cache_group.layer_names[0]
            rep_tensor_cfg = layer_to_tensor_cfg[first_layer_name]
            num_blocks = rep_tensor_cfg.size // kv_cache_spec.page_size_bytes

            attn_backend_cls = self_runner.attn_groups[0][0].backend
            kv_cache_shape = attn_backend_cls.get_kv_cache_shape(
                num_blocks,
                kv_cache_spec.block_size,
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
            )

            num_layers = len(kv_cache_group.layer_names)
            dtype = kv_cache_spec.dtype

            allocated_tensors = cuda_memory.reserve(
                kv_cache_shape,
                kv_cache_spec.block_size,
                dtype,
                getattr(self_runner, "device", torch.device("cuda")).type,
                num_layers,
            )

            return allocated_tensors

        self._mark_as_patched(_patched_allocate_kv_cache_tensors, "_allocate_kv_cache_tensors")
        GPUModelRunner._allocate_kv_cache_tensors = _patched_allocate_kv_cache_tensors
        return True

    def patch_reshape_kv_cache_tensors(self, GPUModelRunner) -> bool:
        """Patch _reshape_kv_cache_tensors."""
        if self._is_already_patched(GPUModelRunner._reshape_kv_cache_tensors, "_reshape_kv_cache_tensors"):
            return True

        def _patched_reshape_kv_cache_tensors(
            self_runner,
            kv_cache_config: Any,
            kv_cache_raw_tensors: List[Any],
        ) -> dict:
            import torch

            kv_caches = {}
            kv_cache_group = kv_cache_config.kv_cache_groups[0]
            for idx, layer_name in enumerate(kv_cache_group.layer_names):
                kv_caches[layer_name] = kv_cache_raw_tensors[idx]
            return kv_caches

        self._mark_as_patched(_patched_reshape_kv_cache_tensors, "_reshape_kv_cache_tensors")
        GPUModelRunner._reshape_kv_cache_tensors = _patched_reshape_kv_cache_tensors
        return True