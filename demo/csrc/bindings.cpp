#include <pybind11/pybind11.h>
#include "include/allocator.h"

namespace py = pybind11;

PYBIND11_MODULE(cuda_memory, m) {
    m.def("init_allocator", &init_global_allocator, 
          py::arg("worker_id"), py::arg("page_size"), py::arg("device_id"), 
          py::arg("min_handles") = 64, py::arg("virtual_size") = 5ULL * 1024 * 1024 * 1024 * 1024,
          "Initialize global allocator");
          
    m.def("release_allocator", &release_global_allocator, "Release global allocator");
    m.def("init_event_pool", &init_global_event_pool, py::arg("pool_size") = 128, "Initialize event pool safely after PyTorch init");
}