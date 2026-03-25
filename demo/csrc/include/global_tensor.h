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
#include <condition_variable>

#include "ipc_utils.h"
#include "utils.h"
#include "worker.h"

// 任务类型枚举
enum class GTTaskType {
    SWITCH_TENSOR, // 最高优先级：切换张量
    MAP,           // 中优先级：映射物理页（属于全局资源）
    UNMAP,         // 最低优先级：解除映射
    ADDRESS_FREE   // 最低优先级：释放虚拟地址
};

struct TensorMeta;

// 统一的任务载体
struct GTTask {
    GTTaskType type;
    
    std::shared_ptr<TensorMeta> tensor; // 仅对 UNMAP 和 ADDRESS_FREE 有意义

    std::vector<int> page_ids; // MAP 和 UNMAP 共享的载体
    
    // UNMAP / FREE 负载
    std::vector<size_t> unmap_indices; 
};

// 独立的无锁单向队列（自旋锁保护，纳秒级开销）
class SpinlockQueue {
public:
    void push_back(const GTTask& task) {
        while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        q.push_back(task);
        lock.clear(std::memory_order_release);
    }

    void push_front(const GTTask& task) {
        while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        q.push_front(task);
        lock.clear(std::memory_order_release);
    }

    bool pop_front(GTTask& task) {
        while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        if (q.empty()) {
            lock.clear(std::memory_order_release);
            return false;
        }
        task = q.front();
        q.pop_front();
        lock.clear(std::memory_order_release);
        return true;
    }

    size_t steal_map_handles(size_t target_count, std::vector<int>& out_handles) {
        if (target_count == 0) return 0;
        size_t stolen = 0;
        
        while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        
        for (auto it = q.begin(); it != q.end() && stolen < target_count; ) {
            if (it->type == GTTaskType::MAP) {
                size_t available = it->page_ids.size();
                size_t needed = target_count - stolen;
                
                if (available <= needed) {
                    out_handles.insert(out_handles.end(), it->page_ids.begin(), it->page_ids.end());
                    stolen += available;
                    it = q.erase(it);
                } else {
                    out_handles.insert(out_handles.end(), it->page_ids.begin(), it->page_ids.begin() + needed);
                    it->page_ids.erase(it->page_ids.begin(), it->page_ids.begin() + needed);
                    stolen += needed;
                    break;
                }
            } else {
                ++it;
            }
        }
        
        lock.clear(std::memory_order_release);
        return stolen;
    }

private:
    std::deque<GTTask> q;
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
};

// 严格优先级任务调度器
class GTTaskPriorityQueue {
public:
    void submit(const GTTask& task) {
        if (task.type == GTTaskType::SWITCH_TENSOR) {
            switch_q.push_back(task);
        } else if (task.type == GTTaskType::MAP) {
            map_q.push_back(task);
        } else { 
            unmap_free_q.push_back(task);
        }
    }

    // 专供被截断的 MAP 任务插队，防止饿死
    void requeue_map(const GTTask& task) {
        map_q.push_front(task);
    }

    void requeue_unmap(const GTTask& task) {
        unmap_free_q.push_front(task);
    }

    bool pop_highest(GTTask& task) {
        if (switch_q.pop_front(task)) return true;
        if (map_q.pop_front(task)) return true;
        if (unmap_free_q.pop_front(task)) return true;
        return false;
    }

    size_t steal_map_handles(size_t target_count, std::vector<int>& out_handles) {
        return map_q.steal_map_handles(target_count, out_handles);
    }

private:
    SpinlockQueue switch_q;
    SpinlockQueue map_q;
    SpinlockQueue unmap_free_q;
};

struct TensorMeta {
    CUdeviceptr v_addr;
    size_t capacity;
    
    // 仅由 Malloc 读写，无需 atomic
    std::atomic<size_t> head;      

    size_t sealed_page_idx;

    // 仅由后台线程写入，Malloc 读取。读写分离边界
    std::atomic<size_t> tail;         
    
    // 预先分配好空间，通过 offset 安全读写
    std::vector<int> mapped_page_ids; 
    
    std::atomic<bool> is_active;
    std::atomic<int> active_allocations; 
    
    std::atomic<size_t> unmapped_pages_count; 
    size_t target_unmap_count; 

    TensorMeta(size_t cap, size_t page_sz) 
        : v_addr(0), capacity(cap), head(0), sealed_page_idx(0), tail(0), 
          is_active(true), active_allocations(0), 
          unmapped_pages_count(0), target_unmap_count(0) {
        mapped_page_ids.resize(capacity / page_sz, -1);
    }
};

class GlobalTensor {
public:
    // 默认大小改为 256GB
    GlobalTensor(Worker* worker,
                 const std::vector<CUmemGenericAllocationHandle>& handles, 
                 int device, 
                 size_t virtual_size = 256ULL * 1024 * 1024 * 1024);
    ~GlobalTensor();

    void* malloc(size_t size, cudaStream_t stream, std::vector<int>& out_page_ids);
    void free(void* ptr, const std::vector<int>& page_ids);
    
    void submit_task(const GTTask& task);

    // 暴露给 Allocator 使用，用于提交 Bypass 回收的 MAP 任务
    void add_pending_map_pages(size_t count); 

    size_t get_required_pages(size_t size);
    size_t reclaim_to_worker(size_t target_count);

    inline size_t get_MAX_MAP_BATCH() {
        return MAX_MAP_BATCH;
    }

    size_t get_available_memory();

    

private:
    void gt_worker_loop(); 
    
    Worker* worker;
    std::vector<CUmemGenericAllocationHandle> cached_handles;
    size_t virtual_size;
    int device;
    CUcontext primary_ctx;

    std::unique_ptr<std::atomic<int>[]> page_ref_counts;

    std::mutex gt_mutex; // 保护 tensors 数组
    std::vector<std::shared_ptr<TensorMeta>> tensors;
    std::shared_ptr<TensorMeta> current_tensor;

    // 控制malloc和reclaim互斥
    std::mutex alloc_mutex;

    GTTaskPriorityQueue task_queue;
    
    std::atomic<size_t> pending_map_pages;
    std::atomic<uint32_t> worker_map_seqlock{0};
    
    // 用于低频重负载的阻塞同步
    std::mutex switch_cv_mutex;
    std::condition_variable switch_cv;

    std::atomic<bool> running;
    std::thread worker_thread;

    std::atomic<int> worker_fetch;

    const size_t MAX_MAP_BATCH = 64;


    // gc_worker_loop 子任务
    void handle_switch_tensor(std::shared_ptr<TensorMeta>& map_target, size_t page_sz);
    
    void handle_map_task(GTTask& task, std::shared_ptr<TensorMeta>& map_target, size_t page_sz);
                         
    void handle_unmap_task(GTTask& task, size_t page_sz);
    
    void handle_address_free_task(GTTask& task);
};

#endif // GLOBAL_TENSOR_H
