#ifndef CUDA_ALLOCATOR_H
#define CUDA_ALLOCATOR_H

#include "worker.h"
#include <cuda_runtime.h>
#include <unistd.h> // for ssize_t
#include "include/concurrentqueue.h"

struct AllocMeta {
    std::vector<int> page_ids;
    bool is_bypass; // 核心：区分释放时要不要销毁虚拟地址
};

class CUDAAllocator {
public:
    CUDAAllocator(const std::string& worker_id, size_t page_sz);
    ~CUDAAllocator();

    // TODO:维护gloabl tensor作为buffer，如果global tensor内足够满足句柄/张量分配，那就从这里走
    // 否则，不从global tensor内拿，走通信申请

    void* malloc(ssize_t size, int device, cudaStream_t stream);
    
    void free(void* ptr, size_t size, int device, cudaStream_t stream);

private:
    Worker worker;

    std::mutex global_tensor_mutex;
    std::mutex bypass_mutex;

    std::mutex map_mutex;
    std::unordered_map<void*, AllocMeta> page_map;

    moodycamel::ConcurrentQueue<int> free_ids;

    void* bypass_allocate(size_t size, int num_pages, int device);
};

void init_global_allocator(const std::string& socket_path, size_t page_size);
void release_global_allocator();

#endif // CUDA_ALLOCATOR_H