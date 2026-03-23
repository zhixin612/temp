import os
import inspect
import importlib
from wrapt.importer import register_post_import_hook

from cuda_memory.patches.patch_base import PatchManager, log_patch_results

PATCH_MODULES = [
    "device_memory_profiler",
    "kv_cache_coordinator",
    "core",
    "worker_base",
    "gpu_model_runner",
    "gpu_worker",
    "kv_cache_utils"
]

def _env_enabled() -> bool:
    return os.getenv("CUDA_MEMORY_AUTOPATCH", "false").lower() in ("true", "1")

def init_patches():
    if not _env_enabled():
        return

    for module_name in PATCH_MODULES:
        patch_module = importlib.import_module(f"cuda_memory.patches.{module_name}")
        
        for name, obj in inspect.getmembers(patch_module, inspect.isclass):
            if obj.__module__ == patch_module.__name__ and hasattr(obj, 'target_module'):
                patch_instance = obj()
                
                def make_hook(instance):
                    def _hook(target_mod):
                        manager = PatchManager(instance.library)
                        manager.register_patches([instance])
                        results = manager.apply_all_patches()
                        log_patch_results(instance.target_module, results)
                    return _hook
                
                register_post_import_hook(make_hook(patch_instance), patch_instance.target_module)

init_patches()