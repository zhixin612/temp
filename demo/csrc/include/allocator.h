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
#include <torch/extension.h>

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
    CUDAAllocator(
        const std::string& worker_id, 
        size_t page_sz, 
        int device_id, 
        int logical_device_id, 
        size_t virtual_size = 256ULL * 1024 * 1024 * 1024
    );
    ~CUDAAllocator();

    void* malloc(ssize_t size, int device, cudaStream_t stream);
    void free(void* ptr, size_t size, int device, cudaStream_t stream);

    std::vector<std::pair<int, uint64_t>> get_handles_and_ids(int count);
    size_t request_memory_and_map(int count);
    void release_handles_by_ids(std::vector<int> ids);
    void release_handles(int count);

    inline int get_device() { return device; }
    inline size_t get_page_size() { return page_size; }
    inline CUmemGenericAllocationHandle get_zero_page_handle() { return zero_page_handle; }
    inline void set_kv_cache_base_addr(uint64_t addr) { kv_cache_base_addr = addr; }
    inline uint64_t get_kv_cache_base_addr() { return kv_cache_base_addr; }


private:
    void prime_handle_pool();
    void maybe_refill_handle_pool();
    bool ensure_allocation_capacity(size_t size);
    size_t bytes_to_pages(size_t bytes) const;

    int physical_device;
    int device;
    int init_handles; 
    size_t page_size; 

    CUcontext primary_ctx;
    int zero_page_id;
    CUmemGenericAllocationHandle zero_page_handle; 
    uint64_t kv_cache_base_addr;

    Worker worker;
    GlobalTensor* global_tensor;

    std::mutex malloc_mutex;
    std::mutex map_mutex;
    std::unordered_map<void*, PtrMeta> page_map;

    static constexpr size_t kLowHandleWatermark = 100;
    static constexpr size_t kHighHandleWatermark = 200;
};

void init_allocator(
    const std::string& socket_path, 
    size_t page_size, 
    int device_id, 
    int logical_device_id, 
    size_t virtual_size = 5ULL * 1024 * 1024 * 1024 * 1024
);
void release_allocator();

// for global memory
size_t request_allocator_memory_and_map(int count);
void release_allocator_handles_by_ids(std::vector<int> ids);
void release_allocator_handles(int count);

// for kv cache
std::vector<std::pair<int, uint64_t>> get_allocator_ids_and_handles(int count);
std::vector<at::Tensor> reserve_kv_virtual_memory(size_t size, size_t itemsize, int num_layers, int blocks_dim_idx);
void map_physical_handles(const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& handle_vals);
void unmap_physical_handle(uint64_t v_addr_offset);

#endif // CUDA_ALLOCATOR_H
