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

#include "concurrentqueue.h"
#include "ipc_utils.h"
#include "utils.h"
#include "worker.h"

// 统一定义 UnmapJob 结构，用于描述一个待解绑的完整任务块
struct UnmapJob {
    CUdeviceptr v_addr;
    size_t capacity;
    std::vector<int> mapped_page_ids;
    size_t transferred_pages;
    size_t current_idx;
    bool is_bypass;

    UnmapJob() : v_addr(0), capacity(0), transferred_pages(0), current_idx(0), is_bypass(false) {}
};

struct TensorMeta {
    CUdeviceptr v_addr;
    size_t capacity;
    size_t head;                     
    size_t tail;                     
    std::unordered_set<void*> active_ptrs; 
    std::vector<int> mapped_page_ids;      
    size_t transferred_pages;        
    bool is_active;                  
    std::mutex mtx;

    TensorMeta(size_t cap) : v_addr(0), capacity(cap), head(0), tail(0), transferred_pages(0), is_active(true) {}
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
    void map_page_to_tail(int page_id);

private:
    void create_new_block();
    
    // 标记块为死亡，推入待解绑队列，取代原本的 free_block
    void mark_block_dead(std::shared_ptr<TensorMeta> block); 

    Worker* worker;
    std::vector<CUmemGenericAllocationHandle> cached_handles;
    size_t virtual_size;
    int device;

    std::mutex gt_mutex; 
    std::vector<std::shared_ptr<TensorMeta>> blocks;
    std::shared_ptr<TensorMeta> current_block;

    moodycamel::ConcurrentQueue<UnmapJob> dead_blocks_queue; // 死亡的 block 队列
};

#endif // GLOBAL_TENSOR_H