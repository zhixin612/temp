import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

SOURCE_DIR = 'csrc'

sources = [
    os.path.join(SOURCE_DIR, 'allocator.cpp'),
    os.path.join(SOURCE_DIR, 'worker.cpp'),
    os.path.join(SOURCE_DIR, 'global_tensor.cpp'),
    os.path.join(SOURCE_DIR, 'bindings.cpp'),
]

include_dirs = [
    os.path.join(SOURCE_DIR, 'include'),
    SOURCE_DIR,
]

ext_modules = [
    CUDAExtension(
        name='cuda_memory.memory_api',
        sources=sources,
        include_dirs=include_dirs,
        libraries=['zmq', 'rt', "cuda"],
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