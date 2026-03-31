import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

SOURCE_DIR = 'csrc'
ZMQ_ROOT = '/root/workspace/libs/zeromq/usr'
ZMQ_INCLUDE_DIR = os.path.join(ZMQ_ROOT, 'include')
ZMQ_LIB_DIR = os.path.join(ZMQ_ROOT, 'lib/x86_64-linux-gnu')

sources = [
    os.path.join(SOURCE_DIR, 'allocator.cpp'),
    os.path.join(SOURCE_DIR, 'worker.cpp'),
    os.path.join(SOURCE_DIR, 'global_tensor.cpp'),
    os.path.join(SOURCE_DIR, 'memory_manager.cpp'),
    os.path.join(SOURCE_DIR, 'bindings.cpp'),
]

include_dirs = [
    os.path.join(SOURCE_DIR, 'include'),
    SOURCE_DIR,
]

libraries = ['rt', 'cuda']
library_dirs = []
runtime_library_dirs = []
extra_link_args = []

if (
    os.path.exists(os.path.join(ZMQ_INCLUDE_DIR, 'zmq.hpp'))
    and os.path.exists(os.path.join(ZMQ_LIB_DIR, 'libzmq.so'))
):
    include_dirs.append(ZMQ_INCLUDE_DIR)
    library_dirs.append(ZMQ_LIB_DIR)
    runtime_library_dirs.append(ZMQ_LIB_DIR)
    extra_link_args.append(os.path.join(ZMQ_LIB_DIR, 'libzmq.so'))

    for dep_name in ('libnorm.so.1', 'libpgm-5.3.so.0'):
        dep_path = os.path.join(ZMQ_LIB_DIR, dep_name)
        if os.path.exists(dep_path):
            extra_link_args.append(dep_path)
else:
    libraries.append('zmq')

ext_modules = [
    CUDAExtension(
        name='cuda_memory.memory_api',
        sources=sources,
        include_dirs=include_dirs,
        libraries=libraries,
        library_dirs=library_dirs,
        runtime_library_dirs=runtime_library_dirs,
        extra_link_args=extra_link_args,
        extra_compile_args={
            'cxx': ['-std=c++17', '-fPIC'], 
            'nvcc': ['-std=c++17'] 
        }
    ),
]

setup(
    name='cuda_memory',
    version='0.1',
    packages=find_packages(include=['cuda_memory', 'cuda_memory.*']),
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension},
    zip_safe=False,
)
