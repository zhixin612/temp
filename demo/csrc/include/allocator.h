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