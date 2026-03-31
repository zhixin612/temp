#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "include/allocator.h"
#include "include/memory_manager.h"

namespace py = pybind11;

PYBIND11_MODULE(memory_api, m) {
    py::class_<ManagedMemoryManager>(m, "_NativeMemoryManager")
        .def(py::init([](int device_id, double memory_usage, size_t page_size) {
                py::gil_scoped_release release;
                MemoryManagerLaunchConfig config;
                config.device_id = device_id;
                config.memory_usage = memory_usage;
                config.page_size = page_size;
                return std::make_unique<ManagedMemoryManager>(config);
            }),
            py::arg("device_id"),
            py::arg("memory_usage") = 0.95,
            py::arg("page_size") = 2ULL * 1024 * 1024,
            "Start a memory manager on a specific GPU."
        )
        .def("shutdown", [](ManagedMemoryManager& self) {
                py::gil_scoped_release release;
                self.shutdown();
            },
            "Stop the memory manager and release all managed pages."
        )
        .def("is_running", &ManagedMemoryManager::is_running)
        .def("get_stats", [](const ManagedMemoryManager& self) {
                const auto& info = self.info();
                py::dict stats;
                stats["device_id"] = info.device_id;
                stats["memory_usage"] = info.memory_usage;
                stats["page_size"] = info.page_size;
                stats["free_bytes"] = info.free_bytes;
                stats["total_bytes"] = info.total_bytes;
                stats["target_bytes"] = info.target_bytes;
                stats["total_pages"] = info.total_pages;
                return stats;
            })
        .def_property_readonly("device_id", &ManagedMemoryManager::device_id)
        .def_property_readonly("memory_usage", &ManagedMemoryManager::memory_usage)
        .def_property_readonly("page_size", &ManagedMemoryManager::page_size)
        .def_property_readonly("free_bytes", &ManagedMemoryManager::free_bytes)
        .def_property_readonly("total_bytes", &ManagedMemoryManager::total_bytes)
        .def_property_readonly("target_bytes", &ManagedMemoryManager::target_bytes)
        .def_property_readonly("total_pages", &ManagedMemoryManager::total_pages);

    m.def("init_allocator", &init_allocator, 
          py::arg("worker_id"), 
          py::arg("page_size"), 
          py::arg("device_id"), 
          py::arg("logical_device_id"),
          py::arg("virtual_size") = 256ULL * 1024 * 1024 * 1024,
          "Initialize allocator");
          
    m.def("release_allocator", &release_allocator, "Release allocator");
    
    m.def("get_ids_and_handles", &get_allocator_ids_and_handles, 
          py::arg("count"), 
          "Return a specified number of handles and their IDs as a list of tuples (id, handle_val)");
          
    m.def("request_memory_and_map", &request_allocator_memory_and_map, 
          py::arg("count"), 
          "Request a certain amount of VRAM pages from Manager and submit MAP tasks");
          
    m.def("release_handles_by_ids", &release_allocator_handles_by_ids, 
          py::arg("ids"), 
          "Reclaim handles by their ids.");
          
    m.def("release_handles", &release_allocator_handles, 
          py::arg("count"), 
          "Reclaim a specified number of handles from the allocator and release them back to Manager");
          
    m.def("reserve_kv_virtual_memory", &reserve_kv_virtual_memory, 
          py::arg("size"), 
          py::arg("itemsize"), 
          py::arg("num_layers"), 
          py::arg("blocks_dim_idx"), 
          "Reserve continuous virtual memory address space and return a list of tensors for each layer.");

    m.def("map_physical_handles", &map_physical_handles, 
          py::arg("offsets"), 
          py::arg("handle_vals"), 
          "Map multiple physical handles to their corresponding virtual memory offsets.");

    m.def("unmap_physical_handle", &unmap_physical_handle, 
          py::arg("v_addr_offset"),
          "Unmap a physical handle from a specific virtual address range");
}
