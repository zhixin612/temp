#ifndef MEMORY_CLIENT_H
#define MEMORY_CLIENT_H

#include <string>
#include <vector>
#include <atomic>
#include <thread>
#include <mutex>
#include <zmq.hpp>

#include "concurrentqueue.h"
#include "ipc_utils.h"
#include <unordered_map>

#include <cuda.h>

// ==========================================
// === 跨平台硬件退让宏 (解决 Cache Bouncing) ===
// ==========================================
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #include <immintrin.h>
    #define CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
    #define CPU_PAUSE() asm volatile("yield" ::: "memory")
#else
    #include <thread>
    #define CPU_PAUSE() std::this_thread::yield()
#endif

class Worker {
public:
    Worker(size_t page_sz, const std::string& identity, int device);
    ~Worker();

    // 仅负责向 Manager 异步发送请求，不阻塞等待
    void requestPages(int num_pages);

    // 从可用队列中获取 num_pages 个页，并返回包含 ID 和 Handle 的结构体
    size_t tryGetHandles(int num_pages, int* out_ptr);

    // 根据 ID 将用完的页还给 Manager
    void releasePagesById(const std::vector<int>& ids);

    inline void recycleHandleIds(const std::vector<int>& ids){
        available_handle_ids.enqueue_bulk(ids.data(), ids.size());
    }

    inline int getAvailableHandleCount() const {return available_handle_ids.size_approx();}
    inline size_t getPageSize() const { return pageSize;}
    inline CUmemGenericAllocationHandle getHandleById(const int pageId) const {return cached_handles[pageId];}

private:
    void connectToServer();
    void heartbeatLoop(const std::string& hb_addr);
    // 后台常驻线程，负责静默接收 Manager 分配的 ID 并压入 available_handle_ids
    void pullAllocatedIdsLoop();

    int device;
    size_t pageSize;
    std::string identity;
    
    zmq::context_t zmq_ctx;

    IpcUtils::SPSCRingBuffer* shm_alloc_res_from_mgr = nullptr; 
    IpcUtils::SPSCRingBuffer* shm_free_req_to_mgr = nullptr;    
    IpcUtils::SPSCRingBuffer* shm_alloc_req_to_mgr = nullptr;   

    uint8_t* shared_bitmap = nullptr; 
    size_t bitmap_size = 0;
    int total_pages = 0;

    std::string shm_bitmap_name;

    std::vector<CUmemGenericAllocationHandle> cached_handles;
    moodycamel::ConcurrentQueue<int> available_handle_ids;
    
    std::atomic<bool> running;
    std::thread heartbeat_thread;
    std::thread pull_thread;
};

#endif // MEMORY_CLIENT_H