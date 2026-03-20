import os
import types
import inspect
import pkgutil
import importlib

from wrapt.importer import when_imported

from cuda_memory.patches.patch_base import PatchManager, log_patch_results
import cuda_memory.patches


def _env_enabled() -> bool:
    return os.getenv("CUDA_MEMORY_AUTOPATCH", "false").lower() in ("true", "1")


@when_imported("vllm")
def _patch_vllm(_vllm: types.ModuleType) -> None:
    if not _env_enabled():
        return

    patch_manager = PatchManager("vllm")
    patches_to_register = []

    

    for _, module_name, ispkg in pkgutil.iter_modules(cuda_memory.patches.__path__):
        if ispkg or module_name == "patch_base":
            continue
        
        module = importlib.import_module(f"cuda_memory.patches.{module_name}")
        
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ == module.__name__:
                patches_to_register.append(obj())

    if patches_to_register:
        patch_manager.register_patches(patches_to_register)

    results = patch_manager.apply_all_patches()

    log_patch_results("vllm", results)