import os
import sys
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext

# === 配置路径 ===
SOURCE_DIR = 'csrc'
CUDA_HOME = os.environ.get('CUDA_HOME', '/usr/local/cuda')

class get_pybind_include(object):
    def __init__(self, user=False):
        self.user = user
    def __str__(self):
        import pybind11
        return pybind11.get_include(self.user)

sources = [
    # 注意：不再需要 bindings.cpp，因为我们在 allocator.cpp 里写了 PYBIND11_MODULE
    os.path.join(SOURCE_DIR, 'allocator.cpp'),
    os.path.join(SOURCE_DIR, 'worker.cpp'),
    os.path.join(SOURCE_DIR, 'global_tensor.cpp'),
    os.path.join(SOURCE_DIR, 'bindings.cpp'),
]

include_dirs = [
    get_pybind_include(),
    get_pybind_include(user=True),
    os.path.join(SOURCE_DIR, 'include'),
    SOURCE_DIR,
    os.path.join(CUDA_HOME, 'include'), 
]

library_dirs = [os.path.join(CUDA_HOME, 'lib64')]

ext_modules = [
    Extension(
        'cuda_memory.memory_api',
        sources=sources,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=['cudart', 'cuda', 'zmq', 'rt'],
        language='c++',
        extra_compile_args={
            'cxx': ['-std=c++17', '-fPIC'], 
            'nvcc': ['-std=c++17', '--compiler-options', '-fPIC'] 
        }
    ),
]

class CUDA_BuildExt(build_ext):
    def build_extensions(self):
        self.compiler.src_extensions.append('.cu')
        default_compiler = self.compiler.compiler_so
        original_compile = self.compiler._compile
        
        def new_compile(obj, src, ext, cc_args, extra_postargs, pp_opts):
            if os.path.splitext(src)[1] == '.cu':
                self.compiler.set_executable('compiler_so', os.path.join(CUDA_HOME, 'bin', 'nvcc'))
                postargs = extra_postargs['nvcc'] if extra_postargs and 'nvcc' in extra_postargs else []
            else:
                self.compiler.set_executable('compiler_so', default_compiler)
                postargs = extra_postargs['cxx'] if extra_postargs and 'cxx' in extra_postargs else []
            return original_compile(obj, src, ext, cc_args, postargs, pp_opts)

        self.compiler._compile = new_compile
        try:
            build_ext.build_extensions(self)
        finally:
            self.compiler._compile = original_compile
            self.compiler.set_executable('compiler_so', default_compiler)

setup(
    name='cuda_memory',
    version='0.1',
    packages=['cuda_memory'],
    ext_modules=ext_modules,
    cmdclass={'build_ext': CUDA_BuildExt},
    setup_requires=['pybind11>=2.5.0'],
    install_requires=['pybind11>=2.5.0'],
    zip_safe=False,
)