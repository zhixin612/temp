#include "include/allocator.h"
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include <pybind11/pybind11.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <future>
#include <chrono>
#include "include/utils.h"

namespace py = pybind11;

static CUDAAllocator* g_allocator = nullptr;
static std::mutex g_mutex;

CUDAAllocator::CUDAAllocator(
        const std::string& worker_id,
        size_t page_sz, 
        int physical_device_id, 
        int min_handles, 
        size_t virtual_size)
    : minimum_retained_handles(min_handles),
      worker(page_sz, worker_id, physical_device_id), 
      gc_running(true) { 

    // 获取 PyTorch 当前线程绑定的逻辑设备号
    int logical_device = 0;
    cudaGetDevice(&logical_device);
    this->device = logical_device; // Allocator 和 GlobalTensor 后续所有操作都只用逻辑 ID

    CUdevice dev;
    DRIVER_CHECK(cuDeviceGet(&dev, this->device));
    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&primary_ctx, dev));

    if (minimum_retained_handles > 0) {
        worker.requestPages(minimum_retained_handles);
    }

    // 初始化 GlobalTensor 时，传入的也是安全的逻辑 ID
    global_tensor = new GlobalTensor(&worker, worker.getCachedHandles(), this->device, virtual_size);

    gc_thread = std::thread(&CUDAAllocator::gc_worker_loop, this);
}

CUDAAllocator::~CUDAAllocator() {
    gc_running.store(false, std::memory_order_release);
    
    if (gc_thread.joinable()) gc_thread.join();

    delete global_tensor; // 释放

    cudaEvent_t event;
    while (event_pool.try_dequeue(event)) {
        cudaEventDestroy(event);
    }
}

cudaEvent_t CUDAAllocator::get_event() {
    cudaEvent_t event;
    if (event_pool.try_dequeue(event)) {
        return event; // 从池子拿
    }
    // 不够了临时创建
    cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    return event;
}

void CUDAAllocator::cycle_event(cudaEvent_t event) {
    event_pool.enqueue(event); // 用完放回池子
}

void* CUDAAllocator::malloc(ssize_t size, int device, cudaStream_t stream) {
    if (unlikely(size <= 0)) return nullptr;
    std::lock_guard<std::mutex> lock(malloc_mutex);
    void* ptr = nullptr;
    
    std::vector<int> alloc_page_ids;
    ptr = global_tensor->malloc(size, stream, alloc_page_ids);

    check_and_replenish_handles();

    if (likely(ptr)) {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        PtrMeta& meta = page_map[ptr];
        meta.ptr = ptr;
        meta.size = size;
        meta.alloc_size = size; 
        meta.device = device;
        meta.page_ids = std::make_shared<std::vector<int>>(std::move(alloc_page_ids));
    } else {
        // 如果 global_tensor 内部的自旋等待都宣告失败并返回了 nullptr，则直接抛出 OOM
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

    // 利用 event 回收，原逻辑保留，但最终触发转移给 GlobalTensor 投递任务
    meta.event = get_event();
    meta.stream = stream;
    cudaEventRecord(meta.event, stream);
    pending_gc_tasks.enqueue(meta);
}

void CUDAAllocator::init_event_pool(int pool_size) {
    for (int i = 0; i < pool_size; ++i) {
        cudaEvent_t event;
        // 此时被调用，绝对使用的是 PyTorch 的 Primary Context
        cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        event_pool.enqueue(event);
    }
}

void CUDAAllocator::gc_worker_loop() {
    DRIVER_CHECK(cuCtxSetCurrent(primary_ctx));

    std::unordered_map<cudaStream_t, std::queue<PtrMeta>> local_stream_queues;
    PtrMeta task;

    while (gc_running.load(std::memory_order_acquire) || pending_gc_tasks.size_approx() > 0) {
        
        while (pending_gc_tasks.try_dequeue(task)) {
            local_stream_queues[task.stream].push(task);
        }

        bool has_ready_task = false;

        for (auto it = local_stream_queues.begin(); it != local_stream_queues.end(); ) {
            auto& q = it->second;
            
            while (!q.empty()) {
                cudaError_t status = cudaEventQuery(q.front().event);
                if (status == cudaSuccess || status != cudaErrorNotReady) {
                    PtrMeta ready_task = q.front();
                    q.pop();

                    // 移除对 is_bypass 的判断与 MAP 切分逻辑，直接交由 global_tensor 释放
                    global_tensor->free(ready_task.ptr, *(ready_task.page_ids));

                    cycle_event(ready_task.event);
                    has_ready_task = true;
                } else {
                    break; 
                }
            }
            
            if (q.empty()) {
                it = local_stream_queues.erase(it);
            } else {
                ++it;
            }
        }

        if (!has_ready_task && pending_gc_tasks.size_approx() == 0) {
            std::this_thread::yield();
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

void init_global_allocator(const std::string& worker_id, size_t page_size, int device_id, int min_handles, size_t virtual_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id, min_handles, virtual_size);
        std::cout << "[Info] Allocator initialized for worker: " << worker_id << std::endl;
    } else {
        std::cout << "[Info] Allocator already initialized." << std::endl;
    }
}

void release_global_allocator() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator) {
        delete g_allocator;
        g_allocator = nullptr;
        std::cout << "[Info] Allocator released." << std::endl;
    }
}

void init_global_event_pool(int pool_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator) {
        g_allocator->init_event_pool(pool_size);
        std::cout << "[Info] Event pool initialized with size: " << pool_size << std::endl;
    } else {
        std::cerr << "[Error] Cannot init event pool: Allocator not initialized yet." << std::endl;
    }
}
