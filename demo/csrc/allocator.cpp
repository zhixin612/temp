#include "include/allocator.h"
#include <iostream>
#include <mutex>
#include <pybind11/pybind11.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace py = pybind11;

// === 全局单例 ===
static CUDAAllocator* g_allocator = nullptr;
static std::mutex g_mutex;

// === 类实现 ===

// 修改1：构造函数参数与新版的 Worker 对齐，传入 worker_id 而非 socket_path
CUDAAllocator::CUDAAllocator(const std::string& worker_id, size_t page_sz)
    : client(page_sz, worker_id) { 
}

CUDAAllocator::~CUDAAllocator() {
    std::cout << "[CUDAAllocator] Destroyed." << std::endl;
}

void* CUDAAllocator::malloc(ssize_t size, int device, cudaStream_t stream) {
    if (size <= 0) return nullptr;

    // 计算需要的页数
    size_t page_sz = client.getPageSize();
    int num_pages = (size + page_sz - 1) / page_sz;

    // 直接拿页，如果不够，内部逻辑会自旋等待或抛出异常
    auto page_handles = client.getHandles(num_pages);

    // TODO: 这里应该使用 CUDA VMM API 进行虚拟内存映射
    // 1. cuMemAddressReserve: 预留一段连续的虚拟内存地址空间
    // 2. cuMemMap: 将上方获取到的 page_handles 映射到预留的连续虚拟地址上
    // 3. cuMemSetAccess: 设置该段虚拟内存的设备读写权限
    // 
    // 目前先保留你原有的假指针占位逻辑：
    void* ptr = nullptr;
    cudaMalloc(&ptr, 1);
    return ptr;
}

void CUDAAllocator::free(void* ptr, size_t size, int device, cudaStream_t stream) {
    if (!ptr) return;

    // TODO: 配合上方 malloc 的 VMM 逻辑，真正的显存释放流程应该是：
    // 1. cuMemUnmap: 解除这块虚拟地址与底层句柄的映射关系
    // 2. cuMemAddressFree: 释放虚拟地址空间
    // 3. 根据 ptr 和 size 计算出其对应的 page_id 列表
    // 4. 调用 client.releasePagesById(ids) 利用 ZMQ 架构将物理页无锁地还给 Manager
    
    // 目前保留你原有的假释放逻辑：
    cudaFree(ptr);
}

// ==========================================
// === 核心部分：导出符号给 PyTorch ===
// ==========================================

extern "C" {

// 对外接口保持 ssize_t，与 Python/PyTorch 接口兼容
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
    // my_free 接收的是 ssize_t，C++ 类接收 size_t
    g_allocator->free(ptr, (size_t)size, device, stream);
}

} // extern "C"

// ==========================================
// === Pybind11 模块定义 ===
// ==========================================

// 修改2：Python 初始化接口同样将 socket_path 改为 worker_id
void init_global_allocator(const std::string& worker_id, size_t page_size) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_allocator == nullptr) {
        g_allocator = new CUDAAllocator(worker_id, page_size);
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