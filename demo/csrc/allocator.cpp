#include "include/allocator.h"
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include <pybind11/pybind11.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <future>

namespace py = pybind11;

// === 全局单例 ===
static CUDAAllocator* g_allocator = nullptr;
static std::mutex g_mutex;

// === 类实现 ===

CUDAAllocator::CUDAAllocator(const std::string& worker_id, size_t page_sz)
    : worker(page_sz, worker_id) { 
}

CUDAAllocator::~CUDAAllocator() {
    std::cout << "[CUDAAllocator] Destroyed." << std::endl;
}

void* CUDAAllocator::malloc(ssize_t size, int device, cudaStream_t stream) {
    if (size <= 0) return nullptr;

    size_t page_sz = worker.getPageSize();
    int num_pages = (size + page_sz - 1) / page_sz;

    void* ptr = nullptr;
    bool allocated_from_global = false;

    // ==========================================
    // 1. 尝试从 Global Tensor 获取 (主路径)
    // ==========================================
    {
        std::lock_guard<std::mutex> lock(global_tensor_mutex);
        
        // TODO: 在这里实现从 global tensor 划分/unmap 获取的逻辑
        // 如果资源足够：
        // ptr = ...
        // allocated_from_global = true;
        
        // 注意：Global Tensor 分配成功后，也需要将分配的 page_ids 记录到 page_map 中，
        // 并设置 is_bypass = false，以保证 free 时能够正确回收物理 ID。
    }

    // ==========================================
    // 旁路逻辑：Global Tensor 空间不足时，向 Manager 申请
    // ==========================================
    if (!allocated_from_global) {
        ptr = bypass_allocate(size, num_pages, device);
    }

    return ptr;
}

void* CUDAAllocator::bypass_allocate(size_t size, int num_pages, int device) {
    std::lock_guard<std::mutex> lock(bypass_mutex);
    size_t page_sz = worker.getPageSize();
    size_t alloc_size = num_pages * page_sz;

    // 是否需要打印日志（超过 1GB 才打印，避免小张量刷屏）
    bool should_profile = (alloc_size >= 1024ULL * 1024ULL * 1024ULL); 

    auto t_start = std::chrono::high_resolution_clock::now();

    CUdeviceptr v_ptr = 0;
    CUresult res = cuMemAddressReserve(&v_ptr, alloc_size, 0, 0, 0);
    if (res != CUDA_SUCCESS) return nullptr;
    void* final_ptr = (void*)v_ptr;

    std::vector<int>* target_ids_ptr = nullptr;
    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        AllocMeta& meta = page_map[final_ptr];
        meta.is_bypass = true;
        meta.page_ids.resize(num_pages);
        target_ids_ptr = &meta.page_ids;
    }

    auto t_req = std::chrono::high_resolution_clock::now();

    worker.requestPages(num_pages);

    int remaining = num_pages;
    int current_offset = 0;
    
    // 性能统计变量
    int yield_count = 0;
    double total_map_time_ms = 0;

    while (remaining > 0) {
        PageBatch batch = worker.tryGetHandles(remaining);
        if (!batch.empty()) {
            int batch_size = batch.size();

            auto t_map_start = std::chrono::high_resolution_clock::now();
            for (size_t i = 0; i < batch.handles.size(); ++i) {
                CUresult m_res = cuMemMap(v_ptr + (current_offset + i) * page_sz, 
                                         page_sz, 0, batch.handles[i], 0);
                if (m_res != CUDA_SUCCESS) {
                    cuMemAddressFree(v_ptr, alloc_size);
                    return nullptr;
                }
            }
            auto t_map_end = std::chrono::high_resolution_clock::now();
            total_map_time_ms += std::chrono::duration<double, std::milli>(t_map_end - t_map_start).count();

            for (int i = 0; i < batch_size; ++i) {
                (*target_ids_ptr)[current_offset + i] = batch.ids[i];
            }

            remaining -= batch_size;
            current_offset += batch_size;
        } else {
            yield_count++;
            std::this_thread::yield();
        }
    }

    auto t_wait_end = std::chrono::high_resolution_clock::now();

    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    res = cuMemSetAccess(v_ptr, alloc_size, &accessDesc, 1);
    if (res != CUDA_SUCCESS) return nullptr;

    auto t_access_end = std::chrono::high_resolution_clock::now();

    // 打印分析报告
    if (should_profile) {
        double t1 = std::chrono::duration<double, std::milli>(t_req - t_start).count();
        double t2 = std::chrono::duration<double, std::milli>(t_wait_end - t_req).count();
        double t3 = std::chrono::duration<double, std::milli>(t_access_end - t_wait_end).count();
        
        printf("\n[C++ Profiler] Bypass Allocation %zu MB (Pages: %d)\n", alloc_size / (1024*1024), num_pages);
        printf("  -> 1. Reserve VA:         %.3f ms\n", t1);
        printf("  -> 2. Wait IPC & Map:     %.3f ms (Yield loop ran %d times!)\n", t2, yield_count);
        printf("        - Pure cuMemMap time: %.3f ms\n", total_map_time_ms);
        printf("  -> 3. cuMemSetAccess:     %.3f ms\n", t3);
    }

    return final_ptr;
}

void CUDAAllocator::free(void* ptr, size_t size, int device, cudaStream_t stream) {
    if (!ptr) return;

    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDAAllocator] Stream sync error before free: %d\n", err);
    }

    std::vector<int> page_ids;
    bool is_bypass = false;

    // 1. 查表：判断这个 ptr 属于哪种分配，并提取物理页 ID
    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        auto it = page_map.find(ptr);
        if (it != page_map.end()) {
            // 提取元数据并从 map 中抹除记录
            page_ids = std::move(it->second.page_ids);
            is_bypass = it->second.is_bypass;
            page_map.erase(it);
        } else {
            fprintf(stderr, "[CUDAAllocator] Warning: ptr %p not found in page_map\n", ptr);
            return;
        }
    }

    size_t page_sz = worker.getPageSize();
    size_t alloc_size = page_ids.size() * page_sz;

    if (alloc_size == 0) return;

    // ==========================================
    // 2. 解除虚拟地址到物理句柄的映射 (Unmap)
    // 无论是 Global Tensor 还是旁路，物理页要回收到 free_ids，就必须与当前虚拟地址解绑
    // ==========================================
    CUresult res = cuMemUnmap((CUdeviceptr)ptr, alloc_size);
    if (res != CUDA_SUCCESS) {
        fprintf(stderr, "[CUDAAllocator] cuMemUnmap failed at ptr: %p\n", ptr);
    }

    // ==========================================
    // 3. 处理虚拟地址 (VA) 的释放
    // ==========================================
    if (is_bypass) {
        // 旁路释放逻辑：彻底销毁临时的虚拟地址空间
        res = cuMemAddressFree((CUdeviceptr)ptr, alloc_size);
        if (res != CUDA_SUCCESS) {
            fprintf(stderr, "[CUDAAllocator] cuMemAddressFree failed at ptr: %p\n", ptr);
        }
    } else {
        // Global Tensor 释放逻辑：
        // 物理页已解绑 (cuMemUnmap)，但保留逻辑地址段不还给 OS。
        // 将这段逻辑地址返还给你的自定义 Global Tensor 缓存池。
        std::lock_guard<std::mutex> lock(global_tensor_mutex);
        // TODO: global_tensor_pool.mark_as_free(ptr, alloc_size);
    }

    // ==========================================
    // 4. 回收物理 ID
    // ==========================================
    // 将解绑后的物理页 ID 放进本地无锁队列缓存
    // free_ids.enqueue_bulk(page_ids.data(), page_ids.size());
    worker.releasePagesById(page_ids);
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

void init_global_allocator(const std::string& worker_id, size_t page_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size);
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