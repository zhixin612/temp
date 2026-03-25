#include "include/allocator.h"
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <future>
#include <chrono>
#include "include/utils.h"

static CUDAAllocator* g_allocator = nullptr;
static std::mutex g_mutex;

CUDAAllocator::CUDAAllocator(
        const std::string& worker_id,
        size_t page_sz, 
        int physical_device_id, 
        int logical_device_id,
        size_t virtual_size)
    : page_size(page_sz), 
      device(logical_device_id), 
      physical_device(physical_device_id),
      worker(page_sz, worker_id, physical_device_id, logical_device_id) { 

    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&primary_ctx, device));

    worker.requestPages(1);
    std::vector<int> zero_id(1);
    size_t fetched = worker.tryGetHandles(1, zero_id.data());
    if (fetched != 1) {
        throw std::runtime_error("Failed to get zero_page handle from Worker.");
    }
    zero_page_id = zero_id[0];
    zero_page_handle = worker.getCachedHandles()[zero_page_id];
    
    // 从 worker 的缓存中提取句柄
    const auto& cached_handles = worker.getCachedHandles();
    zero_page_handle = cached_handles[zero_id[0]];

    // 临时映射并清零 zero_page
    CUdeviceptr temp_ptr;
    DRIVER_CHECK(cuMemAddressReserve(&temp_ptr, page_size, 0, 0, 0));
    DRIVER_CHECK(cuMemMap(temp_ptr, page_size, 0, zero_page_handle, 0));
    
    CUmemAccessDesc access_desc = {};
    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id = this->device;
    access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    
    DRIVER_CHECK(cuMemSetAccess(temp_ptr, page_size, &access_desc, 1));
    DRIVER_CHECK(cuMemsetD8(temp_ptr, 0, page_size)); 
    
    DRIVER_CHECK(cuMemUnmap(temp_ptr, page_size));
    DRIVER_CHECK(cuMemAddressFree(temp_ptr, page_size));

    global_tensor = new GlobalTensor(&worker, worker.getCachedHandles(), this->device, virtual_size);
    prime_handle_pool();
}

CUDAAllocator::~CUDAAllocator() {
    delete global_tensor;
    worker.releasePagesById({zero_page_id});
}

void* CUDAAllocator::malloc(ssize_t size, int device, cudaStream_t stream) {
    if (unlikely(size <= 0)) return nullptr;
    std::lock_guard<std::mutex> lock(malloc_mutex);
    void* ptr = nullptr;
    
    std::vector<int> alloc_page_ids;
    ptr = global_tensor->malloc(size, stream, alloc_page_ids);

    if (!ptr && ensure_allocation_capacity(size)) {
        alloc_page_ids.clear();
        ptr = global_tensor->malloc(size, stream, alloc_page_ids);
    }

    if (likely(ptr)) {
        {
            std::lock_guard<std::mutex> map_lock(map_mutex);
            PtrMeta& meta = page_map[ptr];
            meta.ptr = ptr;
            meta.size = size;
            meta.alloc_size = size; 
            meta.device = device;
            meta.page_ids = std::make_shared<std::vector<int>>(std::move(alloc_page_ids));
        }
        maybe_refill_handle_pool();
    } else {
        throw std::runtime_error("CUDA Out Of Memory: Failed to get enough physical pages from Manager.");
    }

    return ptr;
}

size_t CUDAAllocator::bytes_to_pages(size_t bytes) const {
    if (bytes == 0) return 0;
    return (bytes + page_size - 1) / page_size;
}

void CUDAAllocator::prime_handle_pool() {
    size_t fetched = request_memory_and_map(static_cast<int>(kHighHandleWatermark));
    if (fetched == 0) {
        request_memory_and_map(static_cast<int>(kLowHandleWatermark));
    }
}

void CUDAAllocator::maybe_refill_handle_pool() {
    size_t available_pages = bytes_to_pages(global_tensor->get_available_memory());
    if (available_pages >= kLowHandleWatermark) {
        return;
    }

    size_t refill_pages = kHighHandleWatermark - available_pages;
    size_t minimum_refill = kLowHandleWatermark - available_pages;
    if (refill_pages == 0) {
        return;
    }

    size_t fetched = request_memory_and_map(static_cast<int>(refill_pages));
    if (fetched == 0 && minimum_refill > 0 && minimum_refill != refill_pages) {
        fetched = request_memory_and_map(static_cast<int>(minimum_refill));
        refill_pages = minimum_refill;
    }

    if (fetched > 0 && fetched < refill_pages) {
        LOGW("Allocator watermark refill fetched %zu/%zu pages.", fetched, refill_pages);
    }
}

bool CUDAAllocator::ensure_allocation_capacity(size_t size) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        size_t missing_pages = global_tensor->get_required_pages(size);
        if (missing_pages == 0) {
            return true;
        }

        request_memory_and_map(static_cast<int>(missing_pages));
    }

    return global_tensor->get_required_pages(size) == 0;
}

void CUDAAllocator::free(void* ptr, size_t size, int device, cudaStream_t stream) {
    if (unlikely(!ptr)) return;
    PtrMeta meta;
    {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        auto it = page_map.find(ptr);
        if (it != page_map.end()) {
            meta = it->second;
            page_map.erase(it);
        } else return;
    }

    // for test, isolate cudaLaunchHostFunc to test cuMem APIs
    // global_tensor->free(meta.ptr, *(meta.page_ids));

    // 核心修改：不再使用 Event，直接在当前 Stream 插入回调
    FreeCallbackData* cb_data = new FreeCallbackData{global_tensor, meta.ptr, meta.page_ids};
    
    // cudaLaunchHostFunc 会将回调压入 Stream 队列，GPU 运算到达此处时异步触发
    cudaError_t status = cudaLaunchHostFunc(stream, GC_Callback, cb_data);
    
    if (unlikely(status != cudaSuccess)) {
        // 极小概率的回退保护（例如上下文正在销毁）：降级为同步执行
        global_tensor->free(meta.ptr, *(meta.page_ids));
        delete cb_data;
    }
}

// 返回若干个句柄及其 ID (消费式提取)
std::vector<std::pair<int, uint64_t>> CUDAAllocator::get_handles_and_ids(int count) {
    if (count <= 0) return {};
    
    // 第一步：核心！必须先从 GlobalTensor 的流水线里截流/裁撤出指定的句柄
    // 这会将解绑后的句柄安全地打回给 worker 的 available_handle_ids 队列
    size_t reclaimed = global_tensor->reclaim_to_worker(count);
    
    if (reclaimed == 0) return {}; // 如果实在没资源可回收，直接返回空
    if (reclaimed > count) {
        LOGW("Reclaimed count (%d) exceeds requested count (%d); potential memory leak detected.", reclaimed, count);
    }

    // 第二步：从 worker 的可用队列中提取出刚刚打回来的句柄 ID
    std::vector<int> ids(std::min((int)reclaimed, count));
    size_t fetched = worker.tryGetHandles(std::min(count, (int)reclaimed), ids.data());
    ids.resize(fetched);
    
    // 第三步：打包成 (ID, 句柄值) 供外部 (如 Python/IPC) 使用
    std::vector<std::pair<int, uint64_t>> result;
    result.reserve(fetched);
    
    const auto& cached_handles = worker.getCachedHandles();
    for (int id : ids) {
        // CUmemGenericAllocationHandle 在 CUDA 中通常是 unsigned long long (64位)
        // 强制转换以确保穿过 pybind11 时类型安全
        // 如果底层是结构体/指针，可以使用 memcpy 或 reinterpret_cast
        uint64_t handle_val = (uint64_t)(cached_handles[id]); 
        result.push_back({id, handle_val});
    }
    
    return result;
}

// 请求一定数量的显存，并提交 map 任务 (扩容)
size_t CUDAAllocator::request_memory_and_map(int count) {
    if (count <= 0) return 0;
    
    // 向 Manager 请求物理页
    worker.requestPages(count);
    
    std::vector<int> ids(count);
    size_t fetched = 0;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);

    while (fetched < static_cast<size_t>(count)) {
        fetched += worker.tryGetHandles(count - fetched, ids.data() + fetched);
        if (fetched >= static_cast<size_t>(count)) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        std::this_thread::yield();
    }
    
    if (fetched > 0) {
        ids.resize(fetched);
        
        // 增加 pending 容量屏障
        global_tensor->add_pending_map_pages(fetched);
        
        size_t max_batch = global_tensor->get_MAX_MAP_BATCH();
        
        // 切分 MAP 任务提交
        for (size_t i = 0; i < fetched; i += max_batch) {
            size_t chunk_size = std::min(max_batch, fetched - i);
            GTTask map_task;
            map_task.type = GTTaskType::MAP;
            map_task.page_ids = std::vector<int>(ids.begin() + i, ids.begin() + i + chunk_size);
            global_tensor->submit_task(map_task);
        }
    }

    if (fetched > 0 && fetched < static_cast<size_t>(count)) {
        LOGW("Requested %d pages from manager, but only fetched %zu before timeout.", count, fetched);
    }

    return fetched;
}

void CUDAAllocator::release_handles_by_ids(std::vector<int> ids) {
    worker.releasePagesById(ids);
}

// 释放一定数量的句柄并归还给 Manager (缩容)
void CUDAAllocator::release_handles(int count) {
    if (count <= 0) return;
    
    // 第一步：从 GlobalTensor (流水线) 中强行剥离指定数量的句柄
    // reclaim_to_worker 内部已经调用了 worker->recycleHandleIds，将句柄放入了 available_handle_ids
    size_t reclaimed = global_tensor->reclaim_to_worker(count);
    
    if (reclaimed > 0) {
        std::vector<int> ids_to_release(reclaimed);
        
        // 第二步：从 worker 本地的可用队列中提取出来
        size_t fetched = worker.tryGetHandles(reclaimed, ids_to_release.data());
        ids_to_release.resize(fetched);
        
        // 第三步：彻底调用 releasePagesById，将其物理显存还给操作系统 / Manager
        if (fetched > 0) {
            worker.releasePagesById(ids_to_release);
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

void init_allocator(
    const std::string& worker_id, 
    size_t page_size, 
    int device_id, 
    int logical_device_id, 
    size_t virtual_size
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id, logical_device_id, virtual_size);
        std::cout << "[Info] Allocator initialized for worker: " << worker_id << std::endl;
    } else {
        std::cout << "[Info] Allocator already initialized." << std::endl;
    }
}

void release_allocator() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator) {
        delete g_allocator;
        g_allocator = nullptr;
        std::cout << "[Info] Allocator released." << std::endl;
    }
}

// for global tensor
size_t request_allocator_memory_and_map(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    return g_allocator->request_memory_and_map(count);
}

void release_allocator_handles_by_ids(std::vector<int> ids) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    g_allocator->release_handles_by_ids(ids);
}

void release_allocator_handles(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    g_allocator->release_handles(count);
}

// for kv cache
std::vector<std::pair<int, uint64_t>> get_allocator_ids_and_handles(int count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) throw std::runtime_error("Allocator not initialized!");
    return g_allocator->get_handles_and_ids(count);
}

std::vector<at::Tensor> reserve_kv_virtual_memory(size_t size, size_t itemsize, int num_layers, int blocks_dim_idx) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_allocator) {
        throw std::runtime_error("Allocator not initialized!");
    }

    size_t layer_bytes = size * itemsize;
    size_t total_bytes = layer_bytes * num_layers;
    size_t page_sz = g_allocator->get_page_size();
    
    if (total_bytes % page_sz != 0) {
        throw std::runtime_error("Requested total kv virtual memory size must be a multiple of page_size.");
    }

    CUdeviceptr v_addr = 0;
    DRIVER_CHECK(cuMemAddressReserve(&v_addr, total_bytes, 0, 0, 0));

    CUmemGenericAllocationHandle zero_handle = g_allocator->get_zero_page_handle();
    int device = g_allocator->get_device();

    // 将虚拟内存空间全部 map 到同一个 zero_page 物理句柄上
    for (size_t offset = 0; offset < total_bytes; offset += page_sz) {
        DRIVER_CHECK(cuMemMap(v_addr + offset, page_sz, 0, zero_handle, 0));
    }

    // 设置访问权限
    CUmemAccessDesc access_desc = {};
    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id = device;
    access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DRIVER_CHECK(cuMemSetAccess(v_addr, total_bytes, &access_desc, 1));

    // 记录首地址
    g_allocator->set_kv_cache_base_addr(v_addr);

    // 构建 Tensor 列表 (返回 1D byte tensors，可在 Python 侧进行 .view(dtype) 和 .view(shape))
    auto options = torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kByte);
    std::vector<at::Tensor> layer_tensors;
    layer_tensors.reserve(num_layers);

    for (int i = 0; i < num_layers; ++i) {
        void* ptr = reinterpret_cast<void*>(v_addr + i * layer_bytes);
        // 传入空 deleter 避免 PyTorch 释放这块底层虚拟内存
        layer_tensors.push_back(torch::from_blob(ptr, {static_cast<int64_t>(layer_bytes)}, [](void*){}, options));
    }

    return layer_tensors;
}

void map_physical_handles(const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& handle_vals) {
    if (offsets.size() != handle_vals.size()) {
        throw std::invalid_argument("The number of offsets must match the number of handles.");
    }

    int device = g_allocator->get_device();
    size_t page_size = g_allocator->get_page_size();
    
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    for (size_t i = 0; i < offsets.size(); ++i) {
        // g_allocator 可能是指针或对象，请根据你的实际声明调整为 -> 或 .
        CUdeviceptr ptr = static_cast<CUdeviceptr>(g_allocator->get_kv_cache_base_addr() + offsets[i]);
        CUmemGenericAllocationHandle handle = static_cast<CUmemGenericAllocationHandle>(handle_vals[i]);

        // 1. 解除现有映射
        DRIVER_CHECK(cuMemUnmap(ptr, page_size));

        // 2. 映射新的物理句柄
        DRIVER_CHECK(cuMemMap(ptr, page_size, 0, handle, 0));

        // 3. 重新设置访问权限
        DRIVER_CHECK(cuMemSetAccess(ptr, page_size, &accessDesc, 1));
    }
}

void unmap_physical_handle(uint64_t v_addr_offset) {
    int device = 0;
    cudaGetDevice(&device);
    size_t page_size = g_allocator->get_page_size();
    CUdeviceptr ptr = static_cast<CUdeviceptr>(g_allocator->get_kv_cache_base_addr() + v_addr_offset);

    // 1. 解除现有映射
    DRIVER_CHECK(cuMemUnmap(ptr, page_size));

    // 2. 绑定空句柄
    DRIVER_CHECK(cuMemMap(ptr, page_size, 0, g_allocator->get_zero_page_handle(), 0));

    // 3. 重新设置访问权限以确保地址可被合法访问
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; 
    DRIVER_CHECK(cuMemSetAccess(ptr, page_size, &accessDesc, 1));
}
