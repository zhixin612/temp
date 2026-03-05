#ifndef CUDA_ALLOCATOR_H
#define CUDA_ALLOCATOR_H

#include "worker.h"
#include <cuda_runtime.h>
#include <unistd.h> // for ssize_t
#include "include/concurrentqueue.h"
#include <queue>

// 记录异步释放所需的信息
struct FreeTask {
    cudaEvent_t event;
    void* ptr;
    std::shared_ptr<std::vector<int>> page_ids;
    bool is_bypass;
    size_t alloc_size;
    int device;
    cudaStream_t stream;
};

struct AllocMeta {
    std::shared_ptr<std::vector<int>> page_ids;
    bool is_bypass; 
    int device;
};

class CUDAAllocator {
public:
    CUDAAllocator(const std::string& worker_id, size_t page_sz, int device_id);
    ~CUDAAllocator();

    // TODO:维护gloabl tensor作为buffer，如果global tensor内足够满足句柄/张量分配，那就从这里走
    // 否则，不从global tensor内拿，走通信申请

    void* malloc(ssize_t size, int device, cudaStream_t stream);
    
    void free(void* ptr, size_t size, int device, cudaStream_t stream);

private:
    int device;
    Worker worker;

    std::mutex global_tensor_mutex;
    std::mutex bypass_mutex;

    std::mutex map_mutex;
    std::unordered_map<void*, AllocMeta> page_map;

    moodycamel::ConcurrentQueue<int> free_ids;

    moodycamel::ConcurrentQueue<FreeTask> pending_gc_tasks;  // 刚发起 free，等待轮询
    moodycamel::ConcurrentQueue<FreeTask> ready_unmap_tasks; // Event 已就绪，等待 Unmap

    std::atomic<bool> gc_running;
    std::thread gc_thread;
    std::thread unmap_thread;

    void gc_worker_loop(); 
    void unmap_worker_loop();

    // 将 stream 传入 bypass_allocate
    void* bypass_allocate(size_t size, int num_pages, int device, cudaStream_t stream);
};

void init_global_allocator(const std::string& socket_path, size_t page_size, int device_id);
void release_global_allocator();

#endif // CUDA_ALLOCATOR_H