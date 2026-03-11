#include <pybind11/pybind11.h>
#include "include/allocator.h"

namespace py = pybind11;

PYBIND11_MODULE(cuda_memory, m) {
    m.def("init_allocator", &init_allocator, 
          py::arg("worker_id"), py::arg("page_size"), py::arg("device_id"), 
          py::arg("min_handles") = 64, py::arg("virtual_size") = 256ULL * 1024 * 1024 * 1024,
          "Initialize allocator");
          
    m.def("release_allocator", &release_allocator, "Release allocator");
}