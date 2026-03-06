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

CUDAAllocator::CUDAAllocator(
        const std::string& worker_id,
        size_t page_sz, 
        int physical_device_id, 
        int min_handles, 
        size_t virtual_size)
    : minimum_retained_handles(min_handles), worker(page_sz, worker_id, physical_device_id), gc_running(true) { 
    
    // 获取 PyTorch 当前线程绑定的逻辑设备号
    int logical_device = 0;
    cudaGetDevice(&logical_device);
    this->device = logical_device; // Allocator 和 GlobalTensor 后续所有操作都只用逻辑 ID

    CUdevice dev;
    DRIVER_CHECK(cuDeviceGet(&dev, this->device));
    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&primary_ctx, dev));

    if (minimum_retained_handles > 0) {
        worker.requestPages(minimum_retained_handles);
    }

    // 初始化 GlobalTensor 时，传入的也是安全的逻辑 ID
    global_tensor = new GlobalTensor(&worker, worker.getCachedHandles(), this->device, virtual_size);

    gc_thread = std::thread(&CUDAAllocator::gc_worker_loop, this);
    mmu_thread = std::thread(&CUDAAllocator::mmu_worker_loop, this);
}

CUDAAllocator::~CUDAAllocator() {
    gc_running.store(false, std::memory_order_release);
    
    if (gc_thread.joinable()) gc_thread.join();
    if (mmu_thread.joinable()) mmu_thread.join();

    delete global_tensor; // 释放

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
    // 所有的分配都是串行分配
    std::lock_guard<std::mutex> lock(malloc_mutex);
    void* ptr = nullptr;
    ptr = global_tensor->malloc(size, stream);

    check_and_replenish_handles();

    if (ptr) {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        PtrMeta& meta = page_map[ptr];
        meta.ptr = ptr;
        meta.is_bypass = false; // 标记为非 bypass
        meta.size = size;
        meta.alloc_size = size; 
        meta.device = device;
    } else {
        // Fallback 到 Bypass 分配
        size_t page_sz = worker.getPageSize();
        int num_pages = (size + page_sz - 1) / page_sz;
        ptr = bypass_allocate(size, num_pages, device, stream);
    }
    return ptr;
}

// bypass_allocate只有在本地张量不够，且本地句柄不足时才会执行
void* CUDAAllocator::bypass_allocate(size_t size, int num_pages, int device, cudaStream_t stream) {
    size_t page_sz = worker.getPageSize();
    size_t alloc_size = num_pages * page_sz;

    // 1. 保留虚拟地址
    CUdeviceptr v_ptr = 0;
    DRIVER_CHECK(cuMemAddressReserve(&v_ptr, alloc_size, 0, 0, 0));
    void* final_ptr = (void*)v_ptr;

    auto shared_page_ids = std::make_shared<std::vector<int>>(num_pages);

    // 2. 向 worker 请求并同步映射物理页
    worker.requestPages(num_pages);
    int remaining = num_pages;
    int current_offset = 0;
    int* base_dest_ptr = &((*shared_page_ids)[0]); // 记录起始写入位置

    // 设置最大自旋次数阈值
    const int MAX_SPIN_RETRIES = 500000; 
    int spin_count = 0;

    while (remaining > 0) {
        size_t batch_size = worker.tryGetHandles(remaining, base_dest_ptr + current_offset);
        
        if (batch_size > 0) {
            remaining -= batch_size;
            current_offset += batch_size;
            spin_count = 0; 
        } else {
            spin_count++;
            if (spin_count % 1000 == 0) {
                std::this_thread::yield(); // 出让 CPU 时间片给通信线程
            } else {
                CPU_PAUSE();
            }
            if (spin_count >= MAX_SPIN_RETRIES) {
                if (current_offset > 0) {
                    shared_page_ids->resize(current_offset); 
                    worker.recycleHandleIds(*shared_page_ids);
                }
                throw std::runtime_error("CUDA Out Of Memory: Failed to get enough physical pages from Manager.");
            }
        }
    }

    // 统一进行内存映射
    // 此时所有需要的 id 已经全部在 (*shared_page_ids) 中了
    for (int i = 0; i < num_pages; ++i) {
        int id = (*shared_page_ids)[i];
        DRIVER_CHECK(cuMemMap(
            v_ptr + (i * page_sz), 
            page_sz, 
            0, 
            worker.getHandleById(id), 
            0
        ));
    }

    // 3. 设置读写权限
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DRIVER_CHECK(cuMemSetAccess(v_ptr, alloc_size, &accessDesc, 1));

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

    // 返回给 PyTorch 时，内存已物理就绪， Stream 可直接安全使用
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
    DRIVER_CHECK(cuCtxSetCurrent(primary_ctx));

    std::unordered_map<cudaStream_t, std::queue<PtrMeta>> local_stream_queues;
    PtrMeta task;

    while (gc_running.load(std::memory_order_acquire) || pending_gc_tasks.size_approx() > 0) {
        
        while (pending_gc_tasks.try_dequeue(task)) {
            local_stream_queues[task.stream].push(task);
        }

        bool has_ready_task = false;

        for (auto it = local_stream_queues.begin(); it != local_stream_queues.end(); ) {
            auto& q = it->second;
            
            while (!q.empty()) {
                cudaError_t status = cudaEventQuery(q.front().event);
                if (status == cudaSuccess || status != cudaErrorNotReady) {
                    PtrMeta ready_task = q.front();
                    q.pop();

                    if (ready_task.is_bypass) {
                        // 【修改点】：不释放句柄给 worker，而是转换成 UnmapJob 推入队列
                        UnmapJob job;
                        job.v_addr = (CUdeviceptr)ready_task.ptr;
                        job.capacity = ready_task.alloc_size;
                        job.mapped_page_ids = *(ready_task.page_ids);
                        job.transferred_pages = 0; 
                        job.current_idx = 0;
                        job.is_bypass = true;
                        pending_unmap_jobs.enqueue(job);
                    } else {
                        // 触发 GlobalTensor 的元信息清除，内部会将死的块推到 dead_blocks_queue 中
                        global_tensor->free(ready_task.ptr);
                    }

                    cycle_event(ready_task.event);
                    has_ready_task = true;
                } else {
                    break; 
                }
            }
            
            if (q.empty()) {
                it = local_stream_queues.erase(it);
            } else {
                ++it;
            }
        }

        if (!has_ready_task && pending_gc_tasks.size_approx() == 0) {
            std::this_thread::yield();
        }
    }
}

void CUDAAllocator::mmu_worker_loop() {
    DRIVER_CHECK(cuCtxSetCurrent(primary_ctx));

    MapTask m_task;
    UnmapJob u_job;
    bool has_active_unmap = false;

    while (gc_running.load(std::memory_order_acquire) || 
           pending_unmap_jobs.size_approx() > 0 || 
           pending_map_tasks.size_approx() > 0 ||
           global_tensor->has_dead_blocks_approx() ||
           has_active_unmap) {
        
        // 1. 最高优先级：只要有 Map 作业，就不执行 Unmap，全部消耗完毕
        if (pending_map_tasks.try_dequeue(m_task)) {
            global_tensor->map_page_to_tail(m_task.page_id);
            continue; 
        }

        // 2. 无 Map 作业，尝试获取或继续处理当前的 Unmap 作业
        if (!has_active_unmap) {
            // 首先尝试从 bypass 的解绑队列获取
            if (!pending_unmap_jobs.try_dequeue(u_job)) {
                // 如果没有，再去提取 Global Tensor 内部由于 free 产生的需要解绑的作业
                if (global_tensor->extract_unmap_job(u_job)) {
                    has_active_unmap = true;
                }
            } else {
                has_active_unmap = true;
            }
        }

        if (has_active_unmap) {
            // 每次循环仅解绑一个 handle 大小
            if (u_job.current_idx < u_job.mapped_page_ids.size()) {
                size_t page_sz = worker.getPageSize();
                CUdeviceptr target_addr = u_job.v_addr + u_job.current_idx * page_sz;
                

                CUresult res = cuMemUnmap(target_addr, page_sz);
                if (res != CUDA_SUCCESS) {
                    break; // 上下文已毁，直接退出循环并终止线程
                }
                
                int page_id = u_job.mapped_page_ids[u_job.current_idx];
                
                // 【核心转换】：如果不属于转移到下一个 Block 的尾部页，则将其转为 Map 作业
                // (对于 bypass 而言，transferred_pages 为 0，全部都会生成 MapTask)
                size_t non_transferred_count = u_job.mapped_page_ids.size() - u_job.transferred_pages;
                if (u_job.current_idx < non_transferred_count) {
                    MapTask new_map;
                    new_map.page_id = page_id;
                    pending_map_tasks.enqueue(new_map);
                }
                
                u_job.current_idx++;
            } else {
                CUresult res = cuMemAddressFree(u_job.v_addr, u_job.capacity);
                if (res != CUDA_SUCCESS) {
                    break; // 上下文已毁，安全退出
                }
                has_active_unmap = false;
            }
        } else {
            // 没有任何任务时让出 CPU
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

void init_global_allocator(const std::string& worker_id, size_t page_size, int device_id, int min_handles, size_t virtual_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id, min_handles, virtual_size);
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

void init_global_event_pool(int pool_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator) {
        g_allocator->init_event_pool(pool_size);
        std::cout << "[Info] Event pool initialized with size: " << pool_size << std::endl;
    } else {
        std::cerr << "[Error] Cannot init event pool: Allocator not initialized yet." << std::endl;
    }
}
