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

#include "include/concurrentqueue.h"
#include "global_tensor.h"
#include "worker.h"

struct PtrMeta {
    void* ptr;
    std::shared_ptr<std::vector<int>> page_ids;
    bool is_bypass;
    size_t size;       
    size_t alloc_size; 
    int device;
    cudaStream_t stream;
    cudaEvent_t event; 
};

// MapTask 不再需要 ptr 等参数，仅需 page_id 来推给 global tensor
struct MapTask {
    int page_id;
};

class CUDAAllocator {
public:
    CUDAAllocator(const std::string& worker_id, size_t page_sz, int device_id, int min_handles = 64, size_t virtual_size = 5ULL * 1024 * 1024 * 1024 * 1024);
    ~CUDAAllocator();

    void* malloc(ssize_t size, int device, cudaStream_t stream);
    void free(void* ptr, size_t size, int device, cudaStream_t stream);

    void init_event_pool(int pool_size);

private:
    int device;
    int minimum_retained_handles; 

    CUcontext primary_ctx;
    
    Worker worker;
    GlobalTensor* global_tensor;

    std::mutex malloc_mutex;
    std::mutex map_mutex;
    std::unordered_map<void*, PtrMeta> page_map;

    moodycamel::ConcurrentQueue<PtrMeta> pending_gc_tasks;    
    
    // 修改为 UnmapJob 的无锁队列
    moodycamel::ConcurrentQueue<UnmapJob> pending_unmap_jobs; 
    moodycamel::ConcurrentQueue<MapTask> pending_map_tasks;   

    moodycamel::ConcurrentQueue<cudaEvent_t> event_pool;
    cudaEvent_t get_event();
    void cycle_event(cudaEvent_t event);

    std::atomic<bool> gc_running;
    std::thread gc_thread;
    std::thread mmu_thread; 

    void gc_worker_loop(); 
    void mmu_worker_loop(); 

    void* bypass_allocate(size_t size, int num_pages, int device, cudaStream_t stream);

    inline void check_and_replenish_handles() {
        int available_now = worker.getAvailableHandleCount();
        if (available_now < minimum_retained_handles) {
            worker.requestPages(minimum_retained_handles - available_now);
        }
    }
};

void init_global_allocator(const std::string& socket_path, size_t page_size, int device_id, int min_handles = 64, size_t virtual_size = 5ULL * 1024 * 1024 * 1024 * 1024);
void release_global_allocator();
void init_global_event_pool(int pool_size);

#endif // CUDA_ALLOCATOR_H