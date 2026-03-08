#ifndef GLOBAL_TENSOR_H
#define GLOBAL_TENSOR_H

#include <string>
#include <vector>
#include <atomic>
#include <thread>
#include <mutex>
#include <memory>
#include <cuda.h>
#include <deque>

#include "include/concurrentqueue.h"
#include "include/ipc_utils.h"
#include "include/utils.h"
#include "include/worker.h"

struct UnmapJob {
    CUdeviceptr v_addr;
    size_t capacity;
    size_t mapped_tail;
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
    std::deque<int> mapped_page_ids; // 仅作为中转站，分配后立刻 pop
    bool is_active;         
    std::atomic<int> active_allocations; 

    TensorMeta(size_t cap) : v_addr(0), capacity(cap), head(0), tail(0), is_active(true), active_allocations(0) {}
};

class GlobalTensor {
public:
    GlobalTensor(Worker* worker,
                 const std::vector<CUmemGenericAllocationHandle>& handles, 
                 int device, 
                 size_t virtual_size = 5ULL * 1024 * 1024 * 1024 * 1024);
    ~GlobalTensor();

    void* malloc(size_t size, cudaStream_t stream, std::vector<int>& out_page_ids);
    void free(void* ptr, const std::vector<int>& page_ids);

    bool extract_unmap_job(UnmapJob& job);
    bool has_dead_tensors_approx() const;
    void map_pages_to_tail(const int* page_ids, size_t count);

private:
    void create_new_tensor();
    void mark_tensor_dead(std::shared_ptr<TensorMeta> tensor); 

    Worker* worker;
    std::vector<CUmemGenericAllocationHandle> cached_handles;
    size_t virtual_size;
    int device;

    std::unique_ptr<std::atomic<int>[]> page_ref_counts;

    std::mutex gt_mutex; 
    std::mutex tensor_list_mutex;
    std::vector<std::shared_ptr<TensorMeta>> tensors;
    std::shared_ptr<TensorMeta> current_tensor;

    moodycamel::ConcurrentQueue<UnmapJob> dead_tensors_queue; 
};

#endif // GLOBAL_TENSOR_H