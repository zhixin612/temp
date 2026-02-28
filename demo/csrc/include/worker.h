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

#include <cuda.h>

class Worker {
public:
    // 初始化时需要指定一个唯一的 identity (worker_id)
    Worker(size_t page_sz, const std::string& identity);
    ~Worker();

    // 异步请求页：通过 DEALER 发送信号，页 ID 会由后台线程写入可用队列
    void requestPages(int num_pages);

    // 从本地可用队列中弹出 num_pages 个页，交还给 Manager
    void releasePages(int num_pages);

    // (新增推荐) 实际执行推理后，根据 ID 将用完的页还给 Manager
    void releasePagesById(const std::vector<int>& ids);

    int getAvailableHandleCount();
    size_t getPageSize() const { return pageSize; }
    std::vector<CUmemGenericAllocationHandle> getHandles(int num_pages);
    std::vector<int> allocateIds(int num_pages);

    void flushLocalCache() {
        int dummy;
        while (available_handle_ids.try_dequeue(dummy)) {
            // 抽干本地队列，确保后续 allocateIds 100% 触发 ZMQ 请求
        }
    }

private:
    void connectToServer();
    void heartbeatLoop(const std::string& hb_addr);
    void pullAllocatedIdsLoop();

    size_t pageSize;
    std::string identity;
    
    zmq::context_t zmq_ctx;

    // 共享内存指针 (对于 Worker 来说，pull 是接收分配，push 是释放)
    IpcUtils::SPSCRingBuffer* shm_alloc_res_from_mgr = nullptr; // 接收 Manager 分配好的 ID
    IpcUtils::SPSCRingBuffer* shm_free_req_to_mgr = nullptr;    // 发送要释放的 ID 给 Manager
    IpcUtils::SPSCRingBuffer* shm_alloc_req_to_mgr = nullptr;   // 【新增】发送分配请求 count 给 Manager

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