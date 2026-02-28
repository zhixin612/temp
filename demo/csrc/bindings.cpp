#include <pybind11/pybind11.h>
#include "include/allocator.h"

namespace py = pybind11;

PYBIND11_MODULE(cuda_memory, m) {
    // 绑定的 C++ 符号必须存在
    m.def("init_allocator", &init_global_allocator, "Initialize global allocator");
    m.def("release_allocator", &release_global_allocator, "Release global allocator");
}