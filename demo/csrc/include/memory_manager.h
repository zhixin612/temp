#ifndef MEMORY_MANAGER_H
#define MEMORY_MANAGER_H

#include <cuda_runtime.h>
#include <cuda.h>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <string>
#include <memory>
#include <zmq.hpp>

#include "concurrentqueue.h"
#include "ipc_utils.h"
#include <unordered_set>

class MemoryManager {
public:
    struct PageInfo {
        CUmemGenericAllocationHandle handle;
        int shared_fd;
        size_t size;
        int id;
    };

    struct ClientContext {
        std::string identity;
        
        // 共享内存地址 (Manager 视角)
        IpcUtils::SPSCRingBuffer* shm_alloc_res = nullptr; 
        IpcUtils::SPSCRingBuffer* shm_free_req = nullptr;  
        IpcUtils::SPSCRingBuffer* shm_alloc_req = nullptr; 
        
        std::string shm_alloc_res_name;
        std::string shm_free_req_name;
        std::string shm_alloc_req_name;

        // TODO:目前位图性能不佳，暂时没啥用，考虑后续删除
        std::string shm_bitmap_name;
        uint8_t* shared_bitmap = nullptr; // 专门用于大 Batch 分配
        size_t bitmap_size;

        // 本地记账的变量和锁
        std::unordered_set<int> held_page_ids;
        std::mutex page_mutex;

        
        std::thread alloc_thread; 
        std::thread free_thread;
        std::thread heartbeat_thread;
        std::atomic<bool> active{true};

        ClientContext(const std::string& id) : identity(id) {}
        
        ~ClientContext();
    };

    MemoryManager(int num, size_t size, int device_id);
    ~MemoryManager();

    // 启动管理器的主循环与独立服务
    void start();

private:
    void init(int numPage);
    
    // 核心线程服务
    void start_register_server(); // 处理建立连接时的握手与资源分配

    // 共享内存工具
    IpcUtils::SPSCRingBuffer* create_shm_buffer(const std::string& name);

    int device;
    const size_t pageSize;
    std::atomic<bool> running;
    
    std::vector<PageInfo> all_pages;
    moodycamel::ConcurrentQueue<int> free_queue;

    // ZMQ 通信组件
    zmq::context_t zmq_ctx;
    std::string router_addr;

    std::mutex clients_mutex;
    std::unordered_map<std::string, std::shared_ptr<ClientContext>> clients;
    
    std::thread register_thread;
    std::thread router_thread;
};

#endif // MEMORY_MANAGER_H