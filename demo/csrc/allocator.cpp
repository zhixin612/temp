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
        int handles, 
        size_t virtual_size)
    : init_handles(handles),
      worker(page_sz, worker_id, physical_device_id){ 

    // 获取 PyTorch 当前线程绑定的逻辑设备号
    int logical_device = 0;
    cudaGetDevice(&logical_device);
    this->device = logical_device; // Allocator 和 GlobalTensor 后续所有操作都只用逻辑 ID

    CUdevice dev;
    DRIVER_CHECK(cuDeviceGet(&dev, this->device));
    DRIVER_CHECK(cuDevicePrimaryCtxRetain(&primary_ctx, dev));

    worker.requestPages(init_handles);

    // 初始化 GlobalTensor 时，传入的也是安全的逻辑 ID
    global_tensor = new GlobalTensor(&worker, worker.getCachedHandles(), this->device, virtual_size);
    
    std::vector<int> initial_page_ids(init_handles);
    size_t fetched_count = worker.tryGetHandles(init_handles, initial_page_ids.data());

    // 将提取到的句柄提交为后台 MAP 任务
    if (fetched_count > 0) {
        // 必须先增加 pending 容量，防止初始化的瞬间 malloc 失败
        global_tensor->add_pending_map_pages(fetched_count);

        size_t max_batch = global_tensor->get_MAX_MAP_BATCH();
        
        // 按 MAX_MAP_BATCH 循环切分并提交
        for (size_t i = 0; i < fetched_count; i += max_batch) {
            size_t chunk_size = std::min(max_batch, fetched_count - i);
            
            GTTask map_task;
            map_task.type = GTTaskType::MAP;
            map_task.page_ids = std::vector<int>(
                initial_page_ids.begin() + i, 
                initial_page_ids.begin() + i + chunk_size
            );
            
            global_tensor->submit_task(map_task);
        }
    }
}

CUDAAllocator::~CUDAAllocator() {
    delete global_tensor;
}

void* CUDAAllocator::malloc(ssize_t size, int device, cudaStream_t stream) {
    if (unlikely(size <= 0)) return nullptr;
    std::lock_guard<std::mutex> lock(malloc_mutex);
    void* ptr = nullptr;
    
    std::vector<int> alloc_page_ids;
    ptr = global_tensor->malloc(size, stream, alloc_page_ids);

    if (likely(ptr)) {
        std::lock_guard<std::mutex> map_lock(map_mutex);
        PtrMeta& meta = page_map[ptr];
        meta.ptr = ptr;
        meta.size = size;
        meta.alloc_size = size; 
        meta.device = device;
        meta.page_ids = std::make_shared<std::vector<int>>(std::move(alloc_page_ids));
    } else {
        // 如果 global_tensor 内部的自旋等待都宣告失败并返回了 nullptr，则直接抛出 OOM
        throw std::runtime_error("CUDA Out Of Memory: Failed to get enough physical pages from Manager.");
    }

    return ptr;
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

void init_allocator(const std::string& worker_id, size_t page_size, int device_id, int min_handles, size_t virtual_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size, device_id, min_handles, virtual_size);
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


#ifdef ALLOCATOR_TEST_MAIN
int main() {
    // ---------------------------------------------------------
    // 1. 配置初始化参数
    // ---------------------------------------------------------
    std::string worker_id = "test_worker_1";
    size_t page_size = 2ULL * 1024 * 1024; // 2MB
    int device_id = 7;                     
    int min_handles = 64;                  
    size_t virtual_size = 256ULL * 1024 * 1024 * 1024; // 5TB 虚拟内存空间

    std::cout << "[Main] Initializing allocator..." << std::endl;
    init_allocator(worker_id, page_size, device_id, min_handles, virtual_size);

    // ---------------------------------------------------------
    // 2. 准备分配参数
    // ---------------------------------------------------------
    ssize_t alloc_size_10gb = 10LL * 1024 * 1024 * 1024; 
    cudaStream_t stream = 0; // 默认流

    // ---------------------------------------------------------
    // 3. 执行 10 次：分配 -> 立即释放 -> 休眠 0.5s
    // ---------------------------------------------------------
    for (int i = 0; i < 10; ++i) {
        std::cout << "[Main] Iteration " << i + 1 << "/10: Allocating 10GB..." << std::flush;
        
        try {
            // 分配内存
            void* ptr = my_malloc(alloc_size_10gb, device_id, stream);
            
            if (ptr != nullptr) {
                std::cout << " Success! Ptr: " << ptr << std::endl;
                
                // 立即释放内存
                std::cout << "       -> Freeing immediately..." << std::flush;
                my_free(ptr, alloc_size_10gb, device_id, stream);
                
                std::cout << " Done." << std::endl;
                
            } else {
                std::cerr << " Failed (Returned nullptr)." << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "\n[Error] Exception caught: " << e.what() << std::endl;
        }

        // 线程休眠 0.5 秒
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    // ---------------------------------------------------------
    // 4. 清理环境
    // ---------------------------------------------------------
    // 退出前最后一次确认设备完全同步，防止销毁 global_tensor 时有遗留的 callback
    cudaDeviceSynchronize();

    std::cout << "[Main] Releasing allocator..." << std::endl;
    release_allocator();
    
    std::cout << "[Main] Test completed successfully." << std::endl;

    return 0;
}
#endif