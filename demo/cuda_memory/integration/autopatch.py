import os
import types
import inspect
import importlib

from wrapt.importer import when_imported

from cuda_memory.patches.patch_base import PatchManager, log_patch_results
import cuda_memory.patches

# 在此定义固定的 patch 模块列表，严格按照应用顺序排列
PATCH_MODULES = [
    "device_memory_profiler",
    "kv_cache_coordinator",
    "core",
    "gpu_model_runner",
    "gpu_worker"
]

def _env_enabled() -> bool:
    return os.getenv("CUDA_MEMORY_AUTOPATCH", "false").lower() in ("true", "1")

@when_imported("vllm")
def _patch_vllm(_vllm: types.ModuleType) -> None:
    if not _env_enabled():
        return

    patch_manager = PatchManager("vllm")
    patches_to_register = []

    for module_name in PATCH_MODULES:
        module = importlib.import_module(f"cuda_memory.patches.{module_name}")
        
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ == module.__name__:
                patches_to_register.append(obj())

    if patches_to_register:
        patch_manager.register_patches(patches_to_register)

    results = patch_manager.apply_all_patches()

    log_patch_results("vllm", results)