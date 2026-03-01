#ifndef CUDA_ALLOCATOR_H
#define CUDA_ALLOCATOR_H

#include "worker.h"
#include <cuda_runtime.h>
#include <unistd.h> // for ssize_t

class CUDAAllocator {
public:
    CUDAAllocator(const std::string& worker_id, size_t page_sz);
    ~CUDAAllocator();

    // 注意：这里的 size 是 ssize_t
    void* malloc(ssize_t size, int device, cudaStream_t stream);
    
    // 注意：这里的 size 通常是 size_t (PyTorch 标准 free 接口有时不带 size，但为了兼容我们加上)
    void free(void* ptr, size_t size, int device, cudaStream_t stream);

private:
    Worker worker;
};

void init_global_allocator(const std::string& socket_path, size_t page_size);
void release_global_allocator();

#endif // CUDA_ALLOCATOR_H