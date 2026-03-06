#ifndef GLOBAL_TENSOR_H
#define GLOBAL_TENSOR_H

#include <string>
#include <vector>
#include <atomic>
#include <thread>
#include <mutex>
#include <unordered_set>
#include <memory>
#include <cuda.h>
#include <zmq.hpp>
#include <deque>

#include "concurrentqueue.h"
#include "ipc_utils.h"
#include "utils.h"
#include "worker.h"

// 统一定义 UnmapJob 结构，用于描述一个待解绑的完整任务块
struct UnmapJob {
    CUdeviceptr v_addr;
    size_t capacity;
    std::vector<int> mapped_page_ids;
    size_t current_idx;
    bool is_bypass;

    UnmapJob() : v_addr(0), capacity(0), current_idx(0), is_bypass(false) {}
};

struct TensorMeta {
    CUdeviceptr v_addr;
    size_t capacity;
    size_t head;                     
    size_t tail;                     
    std::unordered_set<void*> active_ptrs; 
    std::deque<int> mapped_page_ids;
    bool is_active;         
    std::mutex mtx;

    TensorMeta(size_t cap) : v_addr(0), capacity(cap), head(0), tail(0), is_active(true) {}
};

class GlobalTensor {
public:
    GlobalTensor(Worker* worker,
                 const std::vector<CUmemGenericAllocationHandle>& handles, 
                 int device, 
                 size_t virtual_size = 5ULL * 1024 * 1024 * 1024 * 1024
                );
    ~GlobalTensor();

    void* malloc(size_t size, cudaStream_t stream);
    void free(void* ptr);

    // --- 新增的供 Allocator 提取 Unmap 作业及映射尾部的接口 ---
    bool extract_unmap_job(UnmapJob& job);
    bool has_dead_blocks_approx() const;
    void map_pages_to_tail(const int* page_ids, size_t count);

private:
    void create_new_tensor();
    
    // 标记块为死亡，推入待解绑队列，取代原本的 free_block
    void mark_tensor_dead(std::shared_ptr<TensorMeta> tensor); 

    Worker* worker;
    std::vector<CUmemGenericAllocationHandle> cached_handles;
    size_t virtual_size;
    int device;

    std::mutex gt_mutex; 
    std::vector<std::shared_ptr<TensorMeta>> tensors;
    std::shared_ptr<TensorMeta> current_tensor;

    moodycamel::ConcurrentQueue<UnmapJob> dead_tensors_queue; // 死亡的 block 队列
};

#endif // GLOBAL_TENSOR_H