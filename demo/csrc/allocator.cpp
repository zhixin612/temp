#include "include/allocator.h"
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include <pybind11/pybind11.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <future>
#include <chrono>

namespace py = pybind11;

static CUDAAllocator* g_allocator = nullptr;
static std::mutex g_mutex;

CUDAAllocator::CUDAAllocator(const std::string& worker_id, size_t page_sz, int device_id)
    : worker(page_sz, worker_id, device_id), gc_running(true), device(device_id) { 
    gc_thread = std::thread(&CUDAAllocator::gc_worker_loop, this);
    unmap_thread = std::thread(&CUDAAllocator::unmap_worker_loop, this);
}

CUDAAllocator::~CUDAAllocator() {
    gc_running.store(false, std::memory_order_release);
    
    if (gc_thread.joinable()) gc_thread.join();
    if (unmap_thread.joinable()) unmap_thread.join();
}

void* CUDAAllocator::malloc(ssize_t size, int device, cudaStream_t stream) {
    if (size <= 0) return nullptr;
    size_t page_sz = worker.getPageSize();
    int num_pages = (size + page_sz - 1) / page_sz;
    void* ptr = nullptr;
    bool allocated_from_global = false;

    // TODO: Global Tensor ...
    
    if (!allocated_from_global) {
        ptr = bypass_allocate(size, num_pages, device, stream);
    }
    return ptr;
}

void* CUDAAllocator::bypass_allocate(size_t size, int num_pages, int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(bypass_mutex);
    size_t page_sz = worker.getPageSize();
    size_t alloc_size = num_pages * page_sz;

    // using namespace std::chrono;
    // auto t0 = steady_clock::now(); // 计时起点

    // 1. 保留虚拟地址
    CUdeviceptr v_ptr = 0;
    CUresult res = cuMemAddressReserve(&v_ptr, alloc_size, 0, 0, 0);
    if (res != CUDA_SUCCESS) return nullptr;
    void* final_ptr = (void*)v_ptr;

    // auto t1 = steady_clock::now(); // 记录 Reserve 耗时

    auto shared_page_ids = std::make_shared<std::vector<int>>(num_pages);

    // 2. 向 worker 请求并同步映射物理页
    worker.requestPages(num_pages);
    int remaining = num_pages;
    int current_offset = 0;
    int* base_dest_ptr = &((*shared_page_ids)[0]); // 记录起始写入位置

    while (remaining > 0) {
        // 直接将队列数据填入 shared_page_ids 的对应偏移位置
        size_t batch_size = worker.tryGetHandles(remaining, base_dest_ptr + current_offset);
        
        if (batch_size > 0) {
            remaining -= batch_size;
            current_offset += batch_size;
        } else {
            // 队列暂时没数据，自旋等待
            CPU_PAUSE();
        }
    }

    // auto t2 = steady_clock::now(); // 记录 Request 耗时

    // 统一进行内存映射
    // 此时所有需要的 id 已经全部在 (*shared_page_ids) 中了
    for (int i = 0; i < num_pages; ++i) {
        int id = (*shared_page_ids)[i];
        cuMemMap(
            v_ptr + (i * page_sz), 
            page_sz, 
            0, 
            worker.getHandleById(id), 
            0
        );
    }

    // auto t3 = steady_clock::now(); // 记录 Map 耗时

    // 3. 设置读写权限
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(v_ptr, alloc_size, &accessDesc, 1);

    // auto t4 = steady_clock::now(); // 记录 Set Access 耗时

    // 4. 注册元数据
    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        AllocMeta& meta = page_map[final_ptr];
        meta.is_bypass = true;
        meta.page_ids = shared_page_ids;
        meta.device = device;
    }

    // // --- 打印测时信息 (单位：微秒) ---
    // auto d_rsv = duration_cast<microseconds>(t1 - t0).count();
    // auto d_req = duration_cast<microseconds>(t2 - t1).count();
    // auto d_map = duration_cast<microseconds>(t3 - t2).count();
    // auto d_acc = duration_cast<microseconds>(t4 - t3).count();
    // printf("BypassAlloc [us] | Rsv: %ld | Req: %ld | Map: %ld | Acc: %ld\n", d_rsv, d_req, d_map, d_acc);

    // 返回给 PyTorch 时，内存已物理就绪，Stream 可直接安全使用
    return final_ptr;
}

void CUDAAllocator::free(void* ptr, size_t size, int device, cudaStream_t stream) {
    if (!ptr) return;

    std::shared_ptr<std::vector<int>> page_ids;
    bool is_bypass = false;

    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        auto it = page_map.find(ptr);
        if (it != page_map.end()) {
            page_ids = it->second.page_ids;
            is_bypass = it->second.is_bypass;
            page_map.erase(it);
        } else {
            return;
        }
    }

    size_t page_sz = worker.getPageSize();
    size_t alloc_size = page_ids->size() * page_sz;
    if (alloc_size == 0) return;

    cudaEvent_t event;
    cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    cudaEventRecord(event, stream);

    pending_gc_tasks.enqueue({event, ptr, page_ids, is_bypass, alloc_size, device, stream});
}

void CUDAAllocator::gc_worker_loop() {
    // 线程局部变量，用来给任务按流分类
    std::unordered_map<cudaStream_t, std::queue<FreeTask>> local_stream_queues;
    FreeTask task;

    while (gc_running.load(std::memory_order_acquire) || pending_gc_tasks.size_approx() > 0) {
        
        // 1. 从无锁队列中榨干新提交的任务，按 stream 分组
        while (pending_gc_tasks.try_dequeue(task)) {
            local_stream_queues[task.stream].push(task);
        }

        bool has_ready_task = false;

        // 2. 轮询各个流的队头
        for (auto it = local_stream_queues.begin(); it != local_stream_queues.end(); ) {
            auto& q = it->second;
            
            while (!q.empty()) {
                cudaError_t status = cudaEventQuery(q.front().event);
                if (status == cudaSuccess) {
                    // 【完全无锁】交给 Unmap 线程
                    ready_unmap_tasks.enqueue(q.front());
                    q.pop();
                    has_ready_task = true;
                } else if (status == cudaErrorNotReady) {
                    break; // 队头没完成，同一 stream 后面的直接跳过
                } else {
                    // 出错了也直接丢给 unmap 去清理，防止死循环
                    ready_unmap_tasks.enqueue(q.front());
                    q.pop();
                    has_ready_task = true;
                }
            }
            
            // 及时清理空流，防止 map 内存泄漏
            if (q.empty()) {
                it = local_stream_queues.erase(it);
            } else {
                ++it;
            }
        }

        // 3. 避免 CPU 100% 空转 (如果队列为空或没有任务 ready)
        if (!has_ready_task && pending_gc_tasks.size_approx() == 0) {
            std::this_thread::yield(); 
        }
    }
}

void CUDAAllocator::unmap_worker_loop() {
    FreeTask task;

    // 注意退出条件：只有当 running 为 false 且 queue 空了才退出
    while (gc_running.load(std::memory_order_acquire) || ready_unmap_tasks.size_approx() > 0) {
        
        if (ready_unmap_tasks.try_dequeue(task)) {
            cudaEventDestroy(task.event);
            this->worker.releasePagesById(*(task.page_ids));

            // cuMemUnmap((CUdeviceptr)task.ptr, task.alloc_size);

            // if (task.is_bypass) {
            //     cuMemAddressFree((CUdeviceptr)task.ptr, task.alloc_size);
            // }
            
            // 提到前面，只要ready to unmap后就可以复用了
            // this->worker.releasePagesById(*(task.page_ids));
        } else {
            // 没有任务时让出 CPU
            std::this_thread::yield();
        }
    }
}

// ==========================================
// === 核心部分：导出符号给 PyTorch ===
// ==========================================

extern "C" {

__attribute__((visibility("default")))
void* my_malloc(ssize_t size, int device, cudaStream_t stream) {
    if (!g_allocator) {
        fprintf(stderr, "[Error] Allocator not initialized! Call init_allocator_py first.\n");
        return nullptr;
    }
    return g_allocator->malloc(size, device, stream);
}

__attribute__((visibility("default")))
void my_free(void* ptr, ssize_t size, int device, cudaStream_t stream) {
    if (!g_allocator) return;
    g_allocator->free(ptr, (size_t)size, device, stream);
}

} // extern "C"

// ==========================================
// === Pybind11 模块定义 ===
// ==========================================

void init_global_allocator(const std::string& worker_id, size_t page_size, int device_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id);
        std::cout << "[Info] Allocator initialized for worker: " << worker_id << std::endl;
    } else {
        std::cout << "[Info] Allocator already initialized." << std::endl;
    }
}

void release_global_allocator() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator) {
        delete g_allocator;
        g_allocator = nullptr;
        std::cout << "[Info] Allocator released." << std::endl;
    }
}