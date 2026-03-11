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
        int handles, 
        size_t virtual_size)
    : init_handles(handles),
      worker(page_sz, worker_id, physical_device_id){ 

    // 获取 PyTorch 当前线程绑定的逻辑设备号
    int logical_device = 0;
    cudaGetDevice(&logical_device);
    this->device = logical_device; // Allocator 和 GlobalTensor 后续所有操作都只用逻辑 ID

    CUdevice dev;
    DRIVER_CHECK(cuDeviceGet(&dev, this->device));
    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&primary_ctx, dev));

    worker.requestPages(init_handles);

    // 初始化 GlobalTensor 时，传入的也是安全的逻辑 ID
    global_tensor = new GlobalTensor(&worker, worker.getCachedHandles(), this->device, virtual_size);
    
    std::vector<int> initial_page_ids(init_handles);
    size_t fetched_count = worker.tryGetHandles(init_handles, initial_page_ids.data());

    // 将提取到的句柄提交为后台 MAP 任务
    if (fetched_count > 0) {
        // 必须先增加 pending 容量，防止初始化的瞬间 malloc 失败
        global_tensor->add_pending_map_pages(fetched_count);

        size_t max_batch = global_tensor->get_MAX_MAP_BATCH();
        
        // 按 MAX_MAP_BATCH 循环切分并提交
        for (size_t i = 0; i < fetched_count; i += max_batch) {
            size_t chunk_size = std::min(max_batch, fetched_count - i);
            
            GTTask map_task;
            map_task.type = GTTaskType::MAP;
            map_task.page_ids = std::vector<int>(
                initial_page_ids.begin() + i, 
                initial_page_ids.begin() + i + chunk_size
            );
            
            global_tensor->submit_task(map_task);
        }
    }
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
    
    std::vector<int> ids(count);
    size_t fetched = worker.tryGetHandles(count, ids.data());
    ids.resize(fetched);
    
    std::vector<std::pair<int, uint64_t>> result;
    result.reserve(fetched);
    
    const auto& cached_handles = worker.getCachedHandles();
    for (int id : ids) {
        // CUmemGenericAllocationHandle 底层通常是 unsigned long long 或句柄指针
        // 这里转为 uint64_t 以便安全穿越 pybind11 边界
        uint64_t handle_val = static_cast<uint64_t>(cached_handles[id]);
        result.push_back({id, handle_val});
    }
    return result;
}

// 请求一定数量的显存，并提交 map 任务 (扩容)
void CUDAAllocator::request_memory_and_map(int count) {
    if (count <= 0) return;
    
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

void init_allocator(const std::string& worker_id, size_t page_size, int device_id, int min_handles, size_t virtual_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id, min_handles, virtual_size);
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

std::vector<std::pair<int, uint64_t>> get_allocator_handles_and_ids(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    return g_allocator->get_handles_and_ids(count);
}

void request_allocator_memory_and_map(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    g_allocator->request_memory_and_map(count);
}

void release_allocator_memory(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    g_allocator->release_memory(count);
}