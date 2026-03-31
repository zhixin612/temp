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
    std::vector<double> init_rates;
    void save_rates_to_file(const std::string& filename);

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

struct MemoryManagerLaunchConfig {
    int device_id = 0;
    double memory_usage = 0.95;
    size_t page_size = 2 * 1024 * 1024;
};

struct MemoryManagerLaunchInfo {
    int device_id = 0;
    double memory_usage = 0.95;
    size_t page_size = 2 * 1024 * 1024;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    size_t target_bytes = 0;
    int total_pages = 0;
};

MemoryManagerLaunchInfo resolve_memory_manager_launch(const MemoryManagerLaunchConfig& config);
void print_memory_manager_launch_info(const MemoryManagerLaunchInfo& info);

class ManagedMemoryManager {
public:
    explicit ManagedMemoryManager(const MemoryManagerLaunchConfig& config);
    ~ManagedMemoryManager();

    void shutdown();
    bool is_running() const;

    inline int device_id() const { return info_.device_id; }
    inline double memory_usage() const { return info_.memory_usage; }
    inline size_t page_size() const { return info_.page_size; }
    inline size_t free_bytes() const { return info_.free_bytes; }
    inline size_t total_bytes() const { return info_.total_bytes; }
    inline size_t target_bytes() const { return info_.target_bytes; }
    inline int total_pages() const { return info_.total_pages; }
    inline const MemoryManagerLaunchInfo& info() const { return info_; }

private:
    MemoryManagerLaunchInfo info_;
    std::unique_ptr<MemoryManager> manager_;
};

#endif // MEMORY_MANAGER_H
