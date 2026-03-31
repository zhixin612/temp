import ctypes
import os
from pathlib import Path


DEFAULT_ZMQ_LIB_DIR = Path("/root/workspace/libs/zeromq/usr/lib/x86_64-linux-gnu")
_LOADED = False


def load_native_dependencies():
    global _LOADED
    if _LOADED:
        return

    lib_dir = Path(os.environ.get("CUDA_MEMORY_ZMQ_LIB_DIR", DEFAULT_ZMQ_LIB_DIR))
    if not lib_dir.exists():
        _LOADED = True
        return

    dlopen_mode = getattr(os, "RTLD_GLOBAL", 0) | getattr(os, "RTLD_NOW", 0)
    for lib_name in ("libpgm-5.3.so.0", "libnorm.so.1", "libzmq.so.5"):
        lib_path = lib_dir / lib_name
        if lib_path.exists():
            ctypes.CDLL(str(lib_path), mode=dlopen_mode)

    _LOADED = True
