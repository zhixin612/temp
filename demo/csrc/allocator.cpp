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
    : minimum_retained_handles(min_handles),
      worker(page_sz, worker_id, physical_device_id), 
      gc_running(true) { 
    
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
    std::lock_guard<std::mutex> lock(malloc_mutex);
    void* ptr = nullptr;
    
    std::vector<int> alloc_page_ids;
    // 传入 alloc_page_ids 承载关联的物理页
    ptr = global_tensor->malloc(size, stream, alloc_page_ids);

    check_and_replenish_handles();

    if (ptr) {
        // LOGI("malloc from global tensor");
        std::lock_guard<std::mutex> map_lock(map_mutex);
        PtrMeta& meta = page_map[ptr];
        meta.ptr = ptr;
        meta.is_bypass = false; 
        meta.size = size;
        meta.alloc_size = size; 
        meta.device = device;
        // 将引用计数覆盖的页记录到 meta 中
        meta.page_ids = std::make_shared<std::vector<int>>(std::move(alloc_page_ids));
    } else {
        // LOGI("malloc from bypass");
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
    const int MAX_SPIN_RETRIES = 1000000; 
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
                        UnmapJob job;
                        job.v_addr = (CUdeviceptr)ready_task.ptr;
                        job.capacity = ready_task.alloc_size;
                        job.mapped_tail = ready_task.alloc_size;
                        job.mapped_page_ids = *(ready_task.page_ids);
                        job.current_idx = 0;
                        job.is_bypass = true;
                        pending_unmap_jobs.enqueue(job);
                    } else {
                        // 携带 page_ids 参数交由 global_tensor 逐页递减引用计数
                        global_tensor->free(ready_task.ptr, *(ready_task.page_ids));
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

    size_t page_sz = worker.getPageSize();
    const size_t BULK_MAP_SIZE = 64;
    int map_batch[BULK_MAP_SIZE];

    std::queue<UnmapJob> local_unmap_queue;

    while (gc_running.load(std::memory_order_acquire) || 
           pending_unmap_jobs.size_approx() > 0 || 
           pending_map_tasks.size_approx() > 0 ||
           global_tensor->has_dead_tensors_approx() ||
           !local_unmap_queue.empty()) {
        
        UnmapJob new_job;
        while (pending_unmap_jobs.try_dequeue(new_job) || global_tensor->extract_unmap_job(new_job)) {
            if (!new_job.mapped_page_ids.empty()) {
                std::vector<int> bulk_ids(new_job.mapped_page_ids.begin(), new_job.mapped_page_ids.end());
                pending_map_tasks.enqueue_bulk(bulk_ids.data(), bulk_ids.size());
                new_job.mapped_page_ids.clear();
            }
            local_unmap_queue.push(new_job);
        }

        size_t map_count = pending_map_tasks.try_dequeue_bulk(map_batch, BULK_MAP_SIZE);
        if (map_count > 0) {
            global_tensor->map_pages_to_tail(map_batch, map_count);
            continue; 
        }

        if (!local_unmap_queue.empty()) {
            auto& u_job = local_unmap_queue.front();
            
            // 1. 先处理物理页解绑
            if (u_job.current_idx < u_job.mapped_tail / page_sz) {
                CUdeviceptr target_addr = u_job.v_addr + u_job.current_idx * page_sz;
                
                CUresult res = cuMemUnmap(target_addr, page_sz);
                if (res != CUDA_SUCCESS) {
                    if (res == CUDA_ERROR_DEINITIALIZED) {
                        break; // CUDA已析构，直接安全退出，交给OS回收
                    }
                    // 此时逻辑已严密，任何 NOT_MAPPED 都是真正的致命 Bug，绝不屏蔽
                    const char* err_name = nullptr;
                    cuGetErrorName(res, &err_name);
                    LOGW("cuMemUnmap failed! res: %d (%s), target_addr: 0x%llx, page_sz: %zu", 
                         (int)res, err_name ? err_name : "UNKNOWN_ERROR", 
                         (unsigned long long)target_addr, page_sz);
                }
                u_job.current_idx++;
            } else {
                // 2. 物理页解绑完毕，判断是否需要释放整块虚拟地址
                if (u_job.capacity > 0) {
                    CUresult res = cuMemAddressFree(u_job.v_addr, u_job.capacity);
                    if (res != CUDA_SUCCESS) {
                        if (res != CUDA_ERROR_DEINITIALIZED) {
                             LOGW("cuMemAddressFree failed with res: %d", (int)res);
                        }
                        break; // 同样，如果析构了也直接退出
                    }
                }
                local_unmap_queue.pop();
            }
        } else {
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
