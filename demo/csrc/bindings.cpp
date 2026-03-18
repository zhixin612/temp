#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "include/allocator.h"

namespace py = pybind11;

PYBIND11_MODULE(memory_api, m) {
    m.def("init_allocator", &init_allocator, 
          py::arg("worker_id"), py::arg("page_size"), py::arg("device_id"), 
          py::arg("virtual_size") = 256ULL * 1024 * 1024 * 1024,
          "Initialize allocator");
          
    m.def("release_allocator", &release_allocator, "Release allocator");
    
    m.def("get_ids_and_handles", &get_allocator_ids_and_handles, 
          py::arg("count"), 
          "Return a specified number of handles and their IDs as a list of tuples (id, handle_val)");
          
    m.def("request_memory_and_map", &request_allocator_memory_and_map, 
          py::arg("count"), 
          "Request a certain amount of VRAM pages from Manager and submit MAP tasks");
          
    m.def("release_memory", &release_allocator_memory, 
          py::arg("count"), 
          "Reclaim a specified number of handles from the allocator and release them back to Manager");
          
    m.def("reserve_virtual_memory", &reserve_virtual_memory, 
          py::arg("size"), 
          "Reserve continuous virtual memory address space, returning the start pointer as uint64");

    m.def("map_physical_handle", &map_physical_handle, 
          py::arg("v_addr_offset"), py::arg("handle"), py::arg("size"), 
          "Map a physical handle to a specific virtual address offset and set RW access");

    m.def("unmap_physical_handle", &unmap_physical_handle, 
          py::arg("v_addr_offset"), py::arg("size"), 
          "Unmap a physical handle from a specific virtual address range");
}