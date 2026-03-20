allocator.h
'''
// allocator.h
#ifndef CUDA_ALLOCATOR_H
#define CUDA_ALLOCATOR_H

#include <cuda_runtime.h>
#include <cuda.h>
#include <unistd.h> 
#include <queue>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <thread>
#include <vector>
#include <memory>

#include "concurrentqueue.h"
#include "global_tensor.h"
#include "worker.h"

struct PtrMeta {
    void* ptr;
    std::shared_ptr<std::vector<int>> page_ids;
    size_t size;       
    size_t alloc_size; 
    int device;
};

struct FreeCallbackData {
    GlobalTensor* global_tensor;
    void* ptr;
    std::shared_ptr<std::vector<int>> page_ids;
};

static void CUDART_CB GC_Callback(void* userData) {
    FreeCallbackData* data = static_cast<FreeCallbackData*>(userData);
    
    // 这里的 free 只有原子操作和队列推送，没有 CUDA API，完美符合 Callback 安全要求
    data->global_tensor->free(data->ptr, *(data->page_ids));
    
    // 清理载体
    delete data;
}

class CUDAAllocator {
public:
    CUDAAllocator(const std::string& worker_id, size_t page_sz, int device_id, size_t virtual_size = 256ULL * 1024 * 1024 * 1024);
    ~CUDAAllocator();

    void* malloc(ssize_t size, int device, cudaStream_t stream);
    void free(void* ptr, size_t size, int device, cudaStream_t stream);

    // 返回若干个句柄及其 ID
    std::vector<std::pair<int, uint64_t>> get_handles_and_ids(int count);
    
    // 请求一定数量的显存，并提交 map 任务
    size_t request_memory_and_map(int count);
    
    // 释放一定数量的句柄并彻底归还
    void release_memory(int count);

private:
    int device;
    int init_handles; 

    CUcontext primary_ctx;

    Worker worker;
    GlobalTensor* global_tensor;

    std::mutex malloc_mutex;
    std::mutex map_mutex;
    std::unordered_map<void*, PtrMeta> page_map;
};

void init_allocator(const std::string& socket_path, size_t page_size, int device_id, size_t virtual_size = 5ULL * 1024 * 1024 * 1024 * 1024);
void release_allocator();

std::vector<std::pair<int, uint64_t>> get_allocator_ids_and_handles(int count);
size_t request_allocator_memory_and_map(int count);
void release_allocator_memory(int count);

uint64_t reserve_virtual_memory(size_t size);
void map_physical_handle(uint64_t v_addr_offset, uint64_t handle, size_t size);
void unmap_physical_handle(uint64_t v_addr_offset, size_t size);

#endif // CUDA_ALLOCATOR_H
'''

allocator.cpp
'''
#include "include/allocator.h"
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <future>
#include <chrono>
#include "include/utils.h"

static CUDAAllocator* g_allocator = nullptr;
static std::mutex g_mutex;

CUDAAllocator::CUDAAllocator(
        const std::string& worker_id,
        size_t page_sz, 
        int physical_device_id, 
        size_t virtual_size)
    : worker(page_sz, worker_id, physical_device_id){ 

    // 获取 PyTorch 当前线程绑定的逻辑设备号
    int logical_device = 0;
    cudaGetDevice(&logical_device);
    this->device = logical_device; // Allocator 和 GlobalTensor 后续所有操作都只用逻辑 ID

    CUdevice dev;
    DRIVER_CHECK(cuDeviceGet(&dev, this->device));
    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&primary_ctx, dev));

    // 初始化 GlobalTensor 时，传入的也是安全的逻辑 ID
    global_tensor = new GlobalTensor(&worker, worker.getCachedHandles(), this->device, virtual_size);
}

CUDAAllocator::~CUDAAllocator() {
    delete global_tensor;
}

void* CUDAAllocator::malloc(ssize_t size, int device, cudaStream_t stream) {
    if (unlikely(size <= 0)) return nullptr;
    std::lock_guard<std::mutex> lock(malloc_mutex);
    void* ptr = nullptr;
    
    std::vector<int> alloc_page_ids;
    ptr = global_tensor->malloc(size, stream, alloc_page_ids);

    if (likely(ptr)) {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        PtrMeta& meta = page_map[ptr];
        meta.ptr = ptr;
        meta.size = size;
        meta.alloc_size = size; 
        meta.device = device;
        meta.page_ids = std::make_shared<std::vector<int>>(std::move(alloc_page_ids));
    } else {
        throw std::runtime_error("CUDA Out Of Memory: Failed to get enough physical pages from Manager.");
    }

    return ptr;
}

void CUDAAllocator::free(void* ptr, size_t size, int device, cudaStream_t stream) {
    if (unlikely(!ptr)) return;
    PtrMeta meta;
    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        auto it = page_map.find(ptr);
        if (it != page_map.end()) {
            meta = it->second;
            page_map.erase(it);
        } else return;
    }

    // for test, isolate cudaLaunchHostFunc to test cuMem APIs
    // global_tensor->free(meta.ptr, *(meta.page_ids));

    // 核心修改：不再使用 Event，直接在当前 Stream 插入回调
    FreeCallbackData* cb_data = new FreeCallbackData{global_tensor, meta.ptr, meta.page_ids};
    
    // cudaLaunchHostFunc 会将回调压入 Stream 队列，GPU 运算到达此处时异步触发
    cudaError_t status = cudaLaunchHostFunc(stream, GC_Callback, cb_data);
    
    if (unlikely(status != cudaSuccess)) {
        // 极小概率的回退保护（例如上下文正在销毁）：降级为同步执行
        global_tensor->free(meta.ptr, *(meta.page_ids));
        delete cb_data;
    }
}

// 返回若干个句柄及其 ID (消费式提取)
std::vector<std::pair<int, uint64_t>> CUDAAllocator::get_handles_and_ids(int count) {
    if (count <= 0) return {};
    
    // 第一步：核心！必须先从 GlobalTensor 的流水线里截流/裁撤出指定的句柄
    // 这会将解绑后的句柄安全地打回给 worker 的 available_handle_ids 队列
    size_t reclaimed = global_tensor->reclaim_to_worker(count);
    
    if (reclaimed == 0) return {}; // 如果实在没资源可回收，直接返回空

    // 第二步：从 worker 的可用队列中提取出刚刚打回来的句柄 ID
    std::vector<int> ids(reclaimed);
    size_t fetched = worker.tryGetHandles(reclaimed, ids.data());
    ids.resize(fetched);
    
    // 第三步：打包成 (ID, 句柄值) 供外部 (如 Python/IPC) 使用
    std::vector<std::pair<int, uint64_t>> result;
    result.reserve(fetched);
    
    const auto& cached_handles = worker.getCachedHandles();
    for (int id : ids) {
        // CUmemGenericAllocationHandle 在 CUDA 中通常是 unsigned long long (64位)
        // 强制转换以确保穿过 pybind11 时类型安全
        // 如果底层是结构体/指针，可以使用 memcpy 或 reinterpret_cast
        uint64_t handle_val = (uint64_t)(cached_handles[id]); 
        result.push_back({id, handle_val});
    }
    
    return result;
}

// 请求一定数量的显存，并提交 map 任务 (扩容)
size_t CUDAAllocator::request_memory_and_map(int count) {
    if (count <= 0) return -1;
    
    // 向 Manager 请求物理页
    worker.requestPages(count);
    
    std::vector<int> ids(count);
    size_t fetched = worker.tryGetHandles(count, ids.data());
    
    if (fetched > 0) {
        ids.resize(fetched);
        
        // 增加 pending 容量屏障
        global_tensor->add_pending_map_pages(fetched);
        
        size_t max_batch = global_tensor->get_MAX_MAP_BATCH();
        
        // 切分 MAP 任务提交
        for (size_t i = 0; i < fetched; i += max_batch) {
            size_t chunk_size = std::min(max_batch, fetched - i);
            GTTask map_task;
            map_task.type = GTTaskType::MAP;
            map_task.page_ids = std::vector<int>(ids.begin() + i, ids.begin() + i + chunk_size);
            global_tensor->submit_task(map_task);
        }
    }

    return fetched;
}

// 释放一定数量的句柄并归还给 Manager (缩容)
void CUDAAllocator::release_memory(int count) {
    if (count <= 0) return;
    
    // 第一步：从 GlobalTensor (流水线) 中强行剥离指定数量的句柄
    // reclaim_to_worker 内部已经调用了 worker->recycleHandleIds，将句柄放入了 available_handle_ids
    size_t reclaimed = global_tensor->reclaim_to_worker(count);
    
    if (reclaimed > 0) {
        std::vector<int> ids_to_release(reclaimed);
        
        // 第二步：从 worker 本地的可用队列中提取出来
        size_t fetched = worker.tryGetHandles(reclaimed, ids_to_release.data());
        ids_to_release.resize(fetched);
        
        // 第三步：彻底调用 releasePagesById，将其物理显存还给操作系统 / Manager
        if (fetched > 0) {
            worker.releasePagesById(ids_to_release);
        }
    }
}

// ==========================================
// === 核心部分：导出符号给 PyTorch ===
// ==========================================

extern "C" {

__attribute__((visibility("default")))
void* my_malloc(ssize_t size, int device, cudaStream_t stream) {
    if (!g_allocator) {
        fprintf(stderr, "[Error] Allocator not initialized! Call init_allocator_py first.\n");
        return nullptr;
    }
    return g_allocator->malloc(size, device, stream);
}

__attribute__((visibility("default")))
void my_free(void* ptr, ssize_t size, int device, cudaStream_t stream) {
    if (!g_allocator) return;
    g_allocator->free(ptr, (size_t)size, device, stream);
}

} // extern "C"

// ==========================================
// === Pybind11 模块定义 ===
// ==========================================

void init_allocator(const std::string& worker_id, size_t page_size, int device_id, size_t virtual_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id, virtual_size);
        std::cout << "[Info] Allocator initialized for worker: " << worker_id << std::endl;
    } else {
        std::cout << "[Info] Allocator already initialized." << std::endl;
    }
}

void release_allocator() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator) {
        delete g_allocator;
        g_allocator = nullptr;
        std::cout << "[Info] Allocator released." << std::endl;
    }
}

std::vector<std::pair<int, uint64_t>> get_allocator_ids_and_handles(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    return g_allocator->get_handles_and_ids(count);
}

size_t request_allocator_memory_and_map(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    return g_allocator->request_memory_and_map(count);
}

void release_allocator_memory(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    g_allocator->release_memory(count);
}

uint64_t reserve_virtual_memory(size_t size) {
    CUdeviceptr v_addr = 0;
    DRIVER_CHECK(cuMemAddressReserve(&v_addr, size, 0, 0, 0));
    return static_cast<uint64_t>(v_addr);
}

void map_physical_handle(uint64_t v_addr_offset, uint64_t handle_val, size_t size) {
    CUmemGenericAllocationHandle handle = static_cast<CUmemGenericAllocationHandle>(handle_val);
    CUdeviceptr ptr = static_cast<CUdeviceptr>(v_addr_offset);

    // 映射物理句柄到虚拟地址
    DRIVER_CHECK(cuMemMap(ptr, size, 0, handle, 0));

    // 获取当前设备并设置读写权限
    int device = 0;
    cudaGetDevice(&device);
    
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    DRIVER_CHECK(cuMemSetAccess(ptr, size, &accessDesc, 1));
}

void unmap_physical_handle(uint64_t v_addr_offset, size_t size) {
    CUdeviceptr ptr = static_cast<CUdeviceptr>(v_addr_offset);
    DRIVER_CHECK(cuMemUnmap(ptr, size));
}
'''

bindings.cpp
'''
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "include/allocator.h"

namespace py = pybind11;

PYBIND11_MODULE(cuda_memory, m) {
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
'''

## 1. C++ 底层 VMM API 扩展与 Python `Allocator` 类封装
必须在底层的 C++ 库 (`cuda_memory`) 中实现并导出 API，同时在 Python 层封装为全局 `Allocator` 类，在 `EngineCore` 初始化前全局实例化。

* **C++ 底层扩展接口 (需用 PyBind11 导出)**:
    * `reserve_virtual_memory(size_t size) -> uint64_t`: 向系统预留一段连续的纯虚拟内存地址空间，返回起始裸指针。
    * `map_physical_handle(uint64_t v_addr_offset, uint64_t handle, size_t size)`: 将物理句柄映射到虚拟地址指定偏移处，并设置读写权限。
    * `unmap_physical_handle(uint64_t v_addr_offset, size_t size)`: 解除特定虚拟地址区间的物理映射。
    * *(复用已有)* `get_allocator_ids_and_handles(int count)` / `release_allocator_memory(int count)`: 终端句柄的申请与释放。

* **全局 Python `Allocator` 类 (在 EngineCore 顶层实例化)**:
    * `__init__`: 执行 `cuda_memory.init_allocator`，并调用 `torch.cuda.memory.change_current_allocator` 接管 PyTorch 默认池化。
    * 提供方法透传调用上述 C++ 接口，供下游 VMMBlockPool 和 GPUModelRunner 调用。
