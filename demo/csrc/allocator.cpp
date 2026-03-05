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
#include "include/utils.h"

namespace py = pybind11;

static CUDAAllocator* g_allocator = nullptr;
static std::mutex g_mutex;

CUDAAllocator::CUDAAllocator(const std::string& worker_id, size_t page_sz, int device_id, int min_handles)
    : minimum_retained_handles(min_handles), worker(page_sz, worker_id, device_id), gc_running(true), device(device_id) { 
    
    // 初始化时，根据参数向 Manager 预先请求一批 page ids
    if (minimum_retained_handles > 0) {
        worker.requestPages(minimum_retained_handles);
    }

    gc_thread = std::thread(&CUDAAllocator::gc_worker_loop, this);
    mmu_thread = std::thread(&CUDAAllocator::mmu_worker_loop, this);
}

CUDAAllocator::~CUDAAllocator() {
    gc_running.store(false, std::memory_order_release);
    
    if (gc_thread.joinable()) gc_thread.join();
    if (mmu_thread.joinable()) mmu_thread.join();

    // 清理 Event 池
    cudaEvent_t event;
    while (event_pool.try_dequeue(event)) {
        cudaEventDestroy(event);
    }
}

cudaEvent_t CUDAAllocator::get_event() {
    cudaEvent_t event;
    if (event_pool.try_dequeue(event)) {
        return event; // 从池子拿
    }
    // 不够了临时创建
    cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    return event;
}

void CUDAAllocator::cycle_event(cudaEvent_t event) {
    event_pool.enqueue(event); // 用完放回池子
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

// bypass_allocate只有在本地张量不够，且本地句柄不足时才会执行
// 判断是否运行 bypass_allocate 的逻辑在malloc中
void* CUDAAllocator::bypass_allocate(size_t size, int num_pages, int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(bypass_mutex);
    size_t page_sz = worker.getPageSize();
    size_t alloc_size = num_pages * page_sz;

    // 1. 保留虚拟地址
    CUdeviceptr v_ptr = 0;
    CUresult res = cuMemAddressReserve(&v_ptr, alloc_size, 0, 0, 0);
    if (res != CUDA_SUCCESS) return nullptr;
    void* final_ptr = (void*)v_ptr;

    auto shared_page_ids = std::make_shared<std::vector<int>>(num_pages);

    // 2. 向 worker 请求并同步映射物理页
    worker.requestPages(num_pages);
    int remaining = num_pages;
    int current_offset = 0;
    int* base_dest_ptr = &((*shared_page_ids)[0]); // 记录起始写入位置

    // 设置最大自旋次数阈值 (因为 CPU_PAUSE 极快，100万次通常在几毫秒到几十毫秒量级)
    const int MAX_SPIN_RETRIES = 1000000; 
    int spin_count = 0;
    bool retry = true;

    while (remaining > 0) {
        // 直接将队列数据填入 shared_page_ids 的对应偏移位置
        size_t batch_size = worker.tryGetHandles(remaining, base_dest_ptr + current_offset);
        
        if (batch_size > 0) {
            remaining -= batch_size;
            current_offset += batch_size;
            spin_count = 0; // 只要取得了进展，就重置计数器
            // 现在的场景下，如果 remaining != 0，那么：
            // 1. 可用id不足
            // 2. 无锁队列中的id被多流/多线程拿了
            // 因此需要再次请求，否则永远等不到。但是设置仅请求一次
            // 如果再请求一次还是拿不到，说明现在global tensor用的很多，抛出错误等上层决策
            // 或者后续再从global tensor申请，大概率能申请到
            if (remaining != 0 && retry) {
                retry = false;
                worker.requestPages(remaining);
            }
        } else {
            spin_count++;
            if (spin_count >= MAX_SPIN_RETRIES) {
                // 抛出 OOM 前，释放已经拿到的物理页，防止显存泄漏
                if (current_offset > 0) {
                    shared_page_ids->resize(current_offset); 
                    worker.releasePagesById(*shared_page_ids);
                }
                // 抛出 runtime_error，pybind11 会自动将其转换为 Python 层的 RuntimeError
                throw std::runtime_error("CUDA Out Of Memory: Failed to get enough physical pages from worker after max retries.");
            }
            // 队列暂时没数据，自旋等待
            CPU_PAUSE();
        }
    }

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

    // 3. 设置读写权限
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(v_ptr, alloc_size, &accessDesc, 1);

    // 4. 注册元数据
    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        PtrMeta& meta = page_map[final_ptr];
        meta.ptr = final_ptr;
        meta.is_bypass = true;
        meta.page_ids = shared_page_ids;
        meta.device = device;
        meta.alloc_size = alloc_size;
        meta.size = size;
    }

    // 返回给 PyTorch 时，内存已物理就绪，Stream 可直接安全使用
    return final_ptr;
}

void CUDAAllocator::free(void* ptr, size_t size, int device, cudaStream_t stream) {
    if (!ptr) return;

    PtrMeta meta;

    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        auto it = page_map.find(ptr);
        if (it != page_map.end()) {
            meta = it->second;
            page_map.erase(it);
        } else {
            LOGW("Failed to find metadata for ptr: %p during free (size: %zu, device: %d), it should not happen", ptr, size, device);
            return;
        }
    }

    if (meta.alloc_size == 0) {
        LOGW("Invalid alloc_size 0 in metadata for ptr: %p during free (requested size: %zu, device: %d), it should not happen", ptr, size, device);
        return;
    }

    // 从池子里无锁拿一个 event
    meta.event = get_event();
    meta.stream = stream;

    cudaEventRecord(meta.event, stream);

    pending_gc_tasks.enqueue(meta);
}

void CUDAAllocator::init_event_pool(int pool_size) {
    for (int i = 0; i < pool_size; ++i) {
        cudaEvent_t event;
        // 此时被调用，绝对使用的是 PyTorch 的 Primary Context
        cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        event_pool.enqueue(event);
    }
}

void CUDAAllocator::gc_worker_loop() {
    // 线程局部变量，用来给任务按流分类
    std::unordered_map<cudaStream_t, std::queue<PtrMeta>> local_stream_queues;
    PtrMeta task;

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
                // 出错了也当作完成去处理，防止死循环
                if (status == cudaSuccess || status != cudaErrorNotReady) {
                    PtrMeta ready_task = q.front();
                    q.pop();

                    // 1) 不返还page id，只有控制层能够主动返还
                    // this->worker.releasePagesById(*(ready_task.page_ids));
                    worker.recycleHandleIds(*(ready_task.page_ids));

                    // 2) 归还 Event 到池子
                    cycle_event(ready_task.event);

                    // 3) 将指针和大小元数据推入 unmap 队列
                    pending_unmap_tasks.enqueue(ready_task);

                    has_ready_task = true;
                } else {
                    break; // 队头没完成，同一 stream 后面的直接跳过
                }
            }
            
            // 及时清理空流，防止 map 内存泄漏
            if (q.empty()) {
                it = local_stream_queues.erase(it);
            } else {
                ++it;
            }
        }

        // 3. 避免 CPU 100% 空转
        if (!has_ready_task && pending_gc_tasks.size_approx() == 0) {
            std::this_thread::yield();
        }
    }
}

void CUDAAllocator::mmu_worker_loop() {
    PtrMeta u_task;
    MapTask m_task;

    while (gc_running.load(std::memory_order_acquire) || pending_unmap_tasks.size_approx() > 0 || pending_map_tasks.size_approx() > 0) {
        
        // 如果 Map 队列不为空，优先或仅处理 Map (根据你的需求留出的口子)
        if (pending_map_tasks.size_approx() > 0) {
            if (pending_map_tasks.try_dequeue(m_task)) {
                // TODO: 在此处理后续增加的异步 Map 逻辑
            }
        } else {
            // Map 的无锁队列为空时，才进行 Unmap 的操作
            if (pending_unmap_tasks.try_dequeue(u_task)) {
                // unmap 比较重，放在此独立线程完成
                cuMemUnmap((CUdeviceptr)u_task.ptr, u_task.alloc_size);

                if (u_task.is_bypass) {
                    cuMemAddressFree((CUdeviceptr)u_task.ptr, u_task.alloc_size);
                }
            } else {
                // 都没有任务时让出 CPU
                std::this_thread::yield();
            }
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

void init_global_allocator(const std::string& worker_id, size_t page_size, int device_id, int min_handles) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id, min_handles);
        std::cout << "[Info] Allocator initialized for worker: " << worker_id 
                  << ", pre-requested minimum_retained_handles: " << min_handles << std::endl;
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

void init_global_event_pool(int pool_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator) {
        g_allocator->init_event_pool(pool_size);
        std::cout << "[Info] Event pool initialized with size: " << pool_size << std::endl;
    } else {
        std::cerr << "[Error] Cannot init event pool: Allocator not initialized yet." << std::endl;
    }
}