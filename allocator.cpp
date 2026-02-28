// allocator.cpp
#include <sys/types.h>
#include <unordered_map>
#include <vector>
#include <assert.h>
#include <cuda_runtime.h>
#include <unistd.h>
#include <stdio.h>
#include <mutex> // 必须引入锁，否则 PyTorch 多线程运行时会崩溃

// 使用互斥锁保护全局状态
static std::mutex global_mutex;
static std::unordered_map<size_t, std::vector<void*>> free_buffers;

extern "C" {

// PyTorch 分配器要求的函数签名
void* managed_alloc(ssize_t byteSize, int device, cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(global_mutex); // 加锁

  if (!byteSize)
    return 0;

  // 1024 字节对齐
  byteSize = ((byteSize - 1) | 1023) + 1;

  // 1. 尝试从空闲缓存中获取 (free_buffers)
  auto& it = free_buffers[byteSize];
  if (it.size()) {
    void *result = it.back();
    it.pop_back();
    // printf("[Alloc-Cache] Size: %lld, Ptr: %p\n", (long long)byteSize, result);
    return result;
  }

  // 定义单个 block 容量 (5GB)
  static const size_t buffer_capacity = 5LLU * 1024 * 1024 * 1024;
  static void* __vma_buffer_addr = 0;
  static unsigned long long __vma_offset = buffer_capacity;

  assert(byteSize <= buffer_capacity); 

  // 2. 尝试从当前 5GB 大块中切分 (Linear Allocation)
  if (__vma_offset + byteSize <= buffer_capacity) {
    void *result = ((char*)__vma_buffer_addr) + __vma_offset;
    __vma_offset += byteSize;
    // printf("[Alloc-Linear] Size: %lld, Ptr: %p\n", (long long)byteSize, result);
    return result;
  }

  // 3. 当前大块不够用了，向 CUDA 申请一个新的 5GB 大块 (Slow Path)
  static int memory_buffer_allocated_count = 0;
  printf("[System] Allocating new 5GB block (Count: %d)...\n", ++memory_buffer_allocated_count);

  if (cudaMalloc(&__vma_buffer_addr, buffer_capacity) != 0) {
    fprintf(stderr, "Runtime Error: CUDA OOM in custom allocator.\n");
    return nullptr; // PyTorch 会捕获这个并抛出 OOM 异常
  }
  
  __vma_offset = 0;
  
  // 递归调用自己，这次会走进逻辑 2
  // 注意：这里需要先解锁再递归吗？不需要，因为递归是在同一个线程栈中，
  // 但为了避免死锁风险和逻辑清晰，直接手动执行逻辑2即可。
  // 为了简单起见，且因为有了 lock_guard，我们直接返回新地址。
  
  void *result = ((char*)__vma_buffer_addr) + __vma_offset;
  __vma_offset += byteSize;
  return result;
}

void managed_free(void* ptr, ssize_t byteSize, int device, cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(global_mutex); // 加锁

  // printf("[Free] Size: %lld, Ptr: %p\n", (long long)byteSize, ptr);

  if (!ptr) return;
  byteSize = ((byteSize - 1) | 1023) + 1;

  // 不真正释放给 OS，而是放入 free_buffers 供下次复用
  free_buffers[byteSize].push_back(ptr);
}

} // extern "C"