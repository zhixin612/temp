#ifndef CUDA_ALLOCATOR_H
#define CUDA_ALLOCATOR_H

#include "worker.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <unistd.h> // for ssize_t
#include "include/concurrentqueue.h"
#include <queue>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <thread>
#include <vector>
#include <memory>

// 统一的元数据结构，记录指针生命周期内所需的所有信息
struct PtrMeta {
    void* ptr;
    std::shared_ptr<std::vector<int>> page_ids;
    bool is_bypass;
    size_t size;       // 请求的物理显存
    size_t alloc_size; // 实际分配物理显存
    int device;
    cudaStream_t stream;
    cudaEvent_t event; // 记录异步释放所需的 event
};

// 预留给 Map 队列的结构体，后续可以扩展具体的 Map 参数
struct MapTask {
    void* ptr;
    size_t alloc_size;
    std::shared_ptr<std::vector<int>> page_ids;
};

class CUDAAllocator {
public:
    // 新增 min_handles 参数，默认值为 64
    CUDAAllocator(const std::string& worker_id, size_t page_sz, int device_id, int min_handles = 64);
    ~CUDAAllocator();

    void* malloc(ssize_t size, int device, cudaStream_t stream);
    void free(void* ptr, size_t size, int device, cudaStream_t stream);

    void init_event_pool(int pool_size);

private:
    int device;
    int minimum_retained_handles; // 记录最少保留的句柄数量
    Worker worker;

    std::mutex global_tensor_mutex;
    std::mutex bypass_mutex;

    std::mutex map_mutex;
    std::unordered_map<void*, PtrMeta> page_map;

    moodycamel::ConcurrentQueue<PtrMeta> pending_gc_tasks;    
    moodycamel::ConcurrentQueue<PtrMeta> pending_unmap_tasks; 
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
};

// 全局初始化函数也加上参数
void init_global_allocator(const std::string& socket_path, size_t page_size, int device_id, int min_handles = 64);
void release_global_allocator();
void init_global_event_pool(int pool_size);

#endif // CUDA_ALLOCATOR_H