#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "include/allocator.h"

namespace py = pybind11;

PYBIND11_MODULE(cuda_memory, m) {
    m.def("init_allocator", &init_allocator, 
          py::arg("worker_id"), py::arg("page_size"), py::arg("device_id"), 
          py::arg("handles") = 64, py::arg("virtual_size") = 256ULL * 1024 * 1024 * 1024,
          "Initialize allocator");
          
    m.def("release_allocator", &release_allocator, "Release allocator");
    
    m.def("get_handles_and_ids", &get_allocator_handles_and_ids, 
          py::arg("count"), 
          "Return a specified number of handles and their IDs as a list of tuples (id, handle_val)");
          
    m.def("request_memory_and_map", &request_allocator_memory_and_map, 
          py::arg("count"), 
          "Request a certain amount of VRAM pages from Manager and submit MAP tasks");
          
    m.def("release_memory", &release_allocator_memory, 
          py::arg("count"), 
          "Reclaim a specified number of handles from the allocator and release them back to Manager");
}