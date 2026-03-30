#include "include/memory_manager.h"
#include <iostream>
#include <chrono>
#include <csignal>
#include <cstring> 

// System headers
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/types.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "include/utils.h"

// 客户端析构，负责清理所有分离的资源
MemoryManager::ClientContext::~ClientContext() {
    active.store(false);
    if (alloc_thread.joinable()) alloc_thread.join();
    if (free_thread.joinable()) free_thread.join();
    if (heartbeat_thread.joinable()) heartbeat_thread.join();
    
    if (shm_alloc_res) munmap(shm_alloc_res, sizeof(IpcUtils::SPSCRingBuffer));
    if (shm_free_req) munmap(shm_free_req, sizeof(IpcUtils::SPSCRingBuffer));
    if (shm_alloc_req) munmap(shm_alloc_req, sizeof(IpcUtils::SPSCRingBuffer));
    
    shm_unlink(shm_alloc_res_name.c_str());
    shm_unlink(shm_free_req_name.c_str());
    shm_unlink(shm_alloc_req_name.c_str());
}

MemoryManager::MemoryManager(int num, size_t size, int device_id) 
    : pageSize(size), free_queue(num), zmq_ctx(1), device(device_id) {
    DRIVER_CHECK(cuInit(0));
    init(num);
    running.store(true);
}

MemoryManager::~MemoryManager() {
    running.store(false);
    
    LOGI("Try to close zmq socket.");
    // 强行关闭 ZMQ Context 会打破所有阻塞的 recv
    zmq_ctx.close();

    LOGI("Wait register_threads to close.");
    if (register_thread.joinable()) register_thread.join();
    
    LOGI("Del all ClientContext.");
    clients.clear(); // 触发所有 ClientContext 析构，清理 SHM 和后台线程

    LOGI("Close all fds.");
    for (auto& page : all_pages) {
        if (page.shared_fd != -1) close(page.shared_fd);
        DRIVER_CHECK(cuMemRelease(page.handle));
    }
}

void MemoryManager::start() {
    // 启动注册监听线程 (新架构下只剩这一个 ZMQ 监听线程)
    register_thread = std::thread(&MemoryManager::start_register_server, this);
}

void MemoryManager::init(int numPage) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

    auto start_time = std::chrono::steady_clock::now();

    for (int i = 0; i < numPage; ++i) {
        CUmemGenericAllocationHandle handle;
        checkCudaErrors(cuMemCreate(&handle, pageSize, &prop, 0));
        int fd = -1;
        DRIVER_CHECK(cuMemExportToShareableHandle((void*)&fd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));

        all_pages.push_back({handle, fd, pageSize, i});
        free_queue.enqueue(i);

        // 进度条与速率更新（降低刷新频率以减少 I/O 性能损耗）
        if ((i + 1) % std::max(1, numPage / 100) == 0 || i == numPage - 1) {
            auto current_time = std::chrono::steady_clock::now();
            std::chrono::duration<double> elapsed = current_time - start_time;
            double rate = (i + 1) / elapsed.count();

            float progress = static_cast<float>(i + 1) / numPage;

            int barWidth = 50;
            int pos = static_cast<int>(barWidth * progress);

            std::cout << "[";
            for (int j = 0; j < barWidth; ++j) {
                if (j < pos) std::cout << "=";
                else if (j == pos) std::cout << ">";
                else std::cout << " ";
            }
            std::cout << "] " << static_cast<int>(progress * 100.0) << "% "
                      << std::fixed << std::setprecision(2) << rate << " pages/s\r" << std::flush;
        }
    }
    std::cout << std::endl; // 结束进度条并换行
    LOGI("Initialized %d pages on device %d.", numPage, device);

    start();
}

IpcUtils::SPSCRingBuffer* MemoryManager::create_shm_buffer(const std::string& name) {
    int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0666);
    if (fd < 0) { LOGE("shm_open failed for %s", name.c_str()); return nullptr; }
    ftruncate(fd, sizeof(IpcUtils::SPSCRingBuffer));
    void* ptr = mmap(0, sizeof(IpcUtils::SPSCRingBuffer), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    
    return new (ptr) IpcUtils::SPSCRingBuffer();
}

void MemoryManager::start_register_server() {
    // 1. 初始化公开的 ZMQ 注册 Socket
    zmq::socket_t rep_socket(zmq_ctx, zmq::socket_type::rep);
    std::string public_addr = "ipc:///tmp/kvcached_register_public_device" + std::to_string(device) + ".ipc";
    rep_socket.bind(public_addr);
    LOGI("Registration server listening on %s", public_addr.c_str());

    // 计算位图大小 (总页数/8 向上取整)
    size_t bitmap_size = (all_pages.size() + 7) / 8;

    while (running.load()) {
        zmq::message_t req;
        try {
            auto res = rep_socket.recv(req, zmq::recv_flags::none);
            if (!res) continue;
        } catch (...) { break; } 

        std::string worker_id = req.to_string();
        LOGI("Processing registration for worker: %s", worker_id.c_str());

        // --- A. 准备资源名称 ---
        std::string temp_uds = "/tmp/uds_handshake_" + worker_id + ".sock";
        std::string shm_alloc_res_name = IpcUtils::generate_random_shm_name("/shm_alloc_res_"); // PUSH manager返回一定数量的page
        std::string shm_free_req_name = IpcUtils::generate_random_shm_name("/shm_free_req_"); // PULL for manager，回收page
        std::string shm_alloc_req_name = IpcUtils::generate_random_shm_name("/shm_alloc_req_"); // PULL manager接收请求数量
        std::string hb_ipc = IpcUtils::generate_random_ipc_addr("ipc:///tmp/hb_");

        // --- B. 物理创建并映射所有资源 (在发送配置给 Worker 之前) ---
        auto create_and_init_shm = [](const std::string& name, size_t size) -> void* {
            int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0666);
            if (fd < 0) throw std::runtime_error("shm_open failed: " + name);
            
            // 必须 ftruncate，否则 Worker 映射时会报 Bus Error 或映射失败
            if (ftruncate(fd, size) == -1) {
                close(fd);
                throw std::runtime_error("ftruncate failed: " + name);
            }
            
            void* ptr = mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed: " + name);
            return ptr;
        };

        auto ctx = std::make_shared<ClientContext>(worker_id);
        ctx->shm_alloc_res_name = shm_alloc_res_name;
        ctx->shm_free_req_name  = shm_free_req_name;
        ctx->shm_alloc_req_name = shm_alloc_req_name;

        try {
            // 1. 分配并初始化 3 个环形队列
            ctx->shm_alloc_res = (IpcUtils::SPSCRingBuffer*)create_and_init_shm(shm_alloc_res_name, sizeof(IpcUtils::SPSCRingBuffer));
            new (ctx->shm_alloc_res) IpcUtils::SPSCRingBuffer(); // 调用构造函数初始化 atomic

            ctx->shm_free_req = (IpcUtils::SPSCRingBuffer*)create_and_init_shm(shm_free_req_name, sizeof(IpcUtils::SPSCRingBuffer));
            new (ctx->shm_free_req) IpcUtils::SPSCRingBuffer();

            ctx->shm_alloc_req = (IpcUtils::SPSCRingBuffer*)create_and_init_shm(shm_alloc_req_name, sizeof(IpcUtils::SPSCRingBuffer));
            new (ctx->shm_alloc_req) IpcUtils::SPSCRingBuffer();

        } catch (const std::exception& e) {
            LOGE("Critical resource creation failed: %s", e.what());
            continue; 
        }

        // --- C. 只有资源全部 Ready 后，才发送通知给 Worker ---
        std::string config = temp_uds + "," + shm_alloc_res_name + "," + 
                             shm_free_req_name + "," + shm_alloc_req_name + "," + hb_ipc;
        
        rep_socket.send(zmq::buffer(config), zmq::send_flags::none);
        
        std::thread([this, ctx, temp_uds, worker_id, hb_ipc]() {
            // --- D. UDS 句柄同步 (用于同步全量 GPU 显存 fd) ---
            int server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
            struct sockaddr_un addr;
            memset(&addr, 0, sizeof(addr));
            addr.sun_family = AF_UNIX;
            strncpy(addr.sun_path, temp_uds.c_str(), sizeof(addr.sun_path) - 1);
            unlink(temp_uds.c_str());
            
            // TODO:这个逻辑假设初始化时worker不会寄，寄了的逻辑还没写，先TODO
            if (bind(server_fd, (struct sockaddr*)&addr, sizeof(addr)) >= 0) {
                listen(server_fd, 1);
                int client_fd = accept(server_fd, NULL, NULL);
                if (client_fd != -1) {
                    int total_pages = (int)all_pages.size();
                    IpcUtils::send_data(client_fd, &total_pages, sizeof(total_pages));
                    
                    std::vector<int> all_fds;
                    for(const auto& p : all_pages) all_fds.push_back(p.shared_fd);
                    IpcUtils::send_fds(client_fd, all_fds);
                    close(client_fd);
                }
                close(server_fd);
                unlink(temp_uds.c_str());
            }

            // 回收线程 (PULL) - 只负责监听共享内存并把 Page 回收到池子
            // TODO:现在回收页没去重，是否重复全靠两端代码实现保证，后续可以考虑加一个去重
            ctx->free_thread = std::thread([this, ctx]() {
                std::vector<int> free_buffer(IpcUtils::SPSCRingBuffer::CAPACITY);
                unsigned idle_rounds = 1;

                while (ctx->active.load() && running.load()) {
                    size_t freed_in_batch = ctx->shm_free_req->pop_bulk(free_buffer.data(), free_buffer.size());
                    
                    if (freed_in_batch > 0) {
                        LOGI("worker %s PULL: freeing %zu pages, now have %zu pages", ctx->identity.c_str(), freed_in_batch, free_queue.size_approx());
                        
                        // 1. 本地记账解除
                        {
                            std::lock_guard<std::mutex> lock(ctx->page_mutex);
                            for (size_t i = 0; i < freed_in_batch; ++i) {
                                ctx->held_page_ids.erase(free_buffer[i]);
                            }
                        }
                        
                        // 2. 回收到全局物理池
                        free_queue.enqueue_bulk(free_buffer.data(), freed_in_batch);
                        cpu_idle_reset(idle_rounds);
                    } else {
                        cpu_idle_backoff(idle_rounds);
                    }
                }
            });

            // 分配线程 (PUSH) - 走控制流获取页数，走数据流下发显存
            ctx->alloc_thread = std::thread([this, ctx]() {
                // 容量开到物理上限，杜绝越界
                std::vector<int> assigned_buffer(all_pages.size()); 
                int alloc_count;
                const size_t max_send = 16384;
                unsigned idle_rounds = 1;

                while (ctx->active.load() && running.load()) {
                    if (ctx->shm_alloc_req->pop(alloc_count)) {
                        if (alloc_count <= 0) {
                            cpu_idle_reset(idle_rounds);
                            continue;
                        }

                        size_t available_pages = free_queue.size_approx();
                        if (available_pages < static_cast<size_t>(alloc_count)) {
                            LOGW("worker %s PUSH: rejecting request for %d pages, only %zu pages available.",
                                 ctx->identity.c_str(), alloc_count, available_pages);
                            cpu_idle_reset(idle_rounds);
                            continue;
                        }

                        size_t actual_count = free_queue.try_dequeue_bulk(assigned_buffer.data(), alloc_count);

                        if (actual_count != static_cast<size_t>(alloc_count)) {
                            if (actual_count > 0) {
                                free_queue.enqueue_bulk(assigned_buffer.data(), actual_count);
                            }
                            LOGW("worker %s PUSH: rejecting request for %d pages after partial dequeue (%zu pages).",
                                 ctx->identity.c_str(), alloc_count, actual_count);
                            cpu_idle_reset(idle_rounds);
                            continue;
                        }

                        LOGI("worker %s PUSH: request for %d pages, send %zu pages.", ctx->identity.c_str(), alloc_count, actual_count);
                        
                        if (actual_count > 0) {
                            AllocResponse header;

                            static_assert(sizeof(AllocResponse) == sizeof(int) * 2, "AllocResponse size mismatch! Must be exactly 2 ints.");
                            size_t header_ints = sizeof(AllocResponse) / sizeof(int);

                            // 模式 A: ID_LIST
                            header.mode = AllocMode::ID_LIST;
                            header.count = actual_count;
                            ctx->shm_alloc_res->push_bulk((int*)&header, header_ints);
                            
                            // 1. 修复死循环：加入活跃状态检查
                            size_t s_cnt = 0;
                            while (s_cnt < actual_count && ctx->active.load() && running.load()) {
                                size_t chunk_size = std::min<size_t>(actual_count - s_cnt, max_send);
                                size_t pushed = ctx->shm_alloc_res->push_bulk(assigned_buffer.data() + s_cnt, chunk_size);
                                s_cnt += pushed;
                                if (pushed < chunk_size) {
                                    cpu_idle_backoff(idle_rounds);
                                } else {
                                    cpu_idle_reset(idle_rounds);
                                }
                            }

                            // 2. 修复记账泄漏：使用统一的 flag 判断是否成功挂载到上下文中
                            bool recorded = false;

                            // 只有在全部 push 成功的情况下，才去尝试记账
                            if (s_cnt == actual_count && ctx->active.load()) {
                                std::lock_guard<std::mutex> lock(ctx->page_mutex);
                                // 拿到锁后再次确认存活状态
                                if (ctx->active.load()) {
                                    for (size_t i = 0; i < actual_count; ++i) {
                                        ctx->held_page_ids.insert(assigned_buffer[i]);
                                    }
                                    recorded = true; // 明确标记记账成功
                                }
                            }

                            // 3. 统一回收逻辑：只要没成功记账，这批 Page 必须无条件退回物理池
                            if (!recorded) {
                                LOGW("Worker %s disconnected during allocation, rolling back %zu pages", ctx->identity.c_str(), actual_count);
                                free_queue.enqueue_bulk(assigned_buffer.data(), actual_count);
                            } else {
                                LOGI("worker %s PUSH: successfully dispatched %zu pages", ctx->identity.c_str(), actual_count);
                            }
                            cpu_idle_reset(idle_rounds);
                        }
                    } else {
                        cpu_idle_backoff(idle_rounds);
                    }
                }
            });

            // --- F. 心跳检测线程 ---
            ctx->heartbeat_thread = std::thread([this, hb_ipc, ctx, worker_id]() {
                zmq::socket_t hb_sock(zmq_ctx, zmq::socket_type::rep);
                hb_sock.bind(hb_ipc);
                hb_sock.set(zmq::sockopt::rcvtimeo, 60000); 
                
                while (ctx->active.load() && running.load()) {
                    zmq::message_t msg;
                    try {
                        if (hb_sock.recv(msg, zmq::recv_flags::none)) {
                            hb_sock.send(zmq::buffer("ACK"), zmq::send_flags::none);
                            if (msg.to_string() == "BYE") {
                                ctx->active.store(false);
                                break;
                            }
                        } else {
                            LOGW("Worker %s lost heartbeat timeout!", worker_id.c_str());
                            ctx->active.store(false);
                            break; // 退出 while 循环
                        }
                    } catch (...) { break; }
                }
                
                // 1. 先回收该 Worker 持有的所有物理页 (这步非常快，不需要脱离线程)
                {
                    std::lock_guard<std::mutex> lock(ctx->page_mutex);
                    if (!ctx->held_page_ids.empty()) {
                        std::vector<int> to_ret(ctx->held_page_ids.begin(), ctx->held_page_ids.end());
                        free_queue.enqueue_bulk(to_ret.data(), to_ret.size());
                        LOGI("Worker %s dead, reclaim %zu pages, own %zu pages now", ctx->identity.c_str(), ctx->held_page_ids.size(), free_queue.size_approx());
                        ctx->held_page_ids.clear();
                    }
                }

                // 2. 额外开一个脱离线程去进行资源级的销毁
                // 注意：这里绝对不能 capture `ctx`，否则引用计数降不到 0，无法触发析构！
                if (!running.load()) return; // 如果是整个 Manager 正在退出，就不需要额外清理了
                
                std::thread([this, worker_id]() {
                    // 让出时间片，确保父辈的 heartbeat_thread 能够走完最后的花括号彻底结束
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    
                    std::lock_guard<std::mutex> lock(this->clients_mutex);
                    // erase 会将 shared_ptr 计数清零，调用 ~ClientContext
                    // 此时 join heartbeat_thread 将非常顺利
                    size_t removed = this->clients.erase(worker_id); 
                    if (removed > 0) {
                        LOGI("System resources (SHM/Threads) for worker %s fully cleaned up.", worker_id.c_str());
                    }
                }).detach();

            });

            {
                std::lock_guard<std::mutex> lock(clients_mutex);
                clients[worker_id] = ctx;
            }
            LOGI("Worker %s fully synchronized and ready.", worker_id.c_str());
        }).detach();
    }
}

#include <atomic>
std::atomic<bool> keep_running{true};

void signal_handler(int) {
    keep_running.store(false);
}

int main(int argc, char* argv[]) {
    // 忽略 SIGPIPE 信号，防止对端断开连接时导致服务端直接 Crash
    signal(SIGPIPE, SIG_IGN);
    
    // 2. 注册信号捕获
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    // 1. 解析命令行参数获取 device_id，默认值为 0
    int device_id = 0;
    if (argc > 1) {
        try {
            device_id = std::stoi(argv[1]);
        } catch (const std::exception& e) {
            std::cerr << "[Warning] Invalid device ID argument: " << argv[1] 
                      << ". Using default device 0.\n";
            device_id = 0;
        }
    }
    double memory_usage = 0.95;
    if (argc > 2) {
        try {
            memory_usage = std::stod(argv[2]);
        } catch (const std::exception& e) {
            std::cerr << "[Warning] Invalid memory usage: " << argv[2] 
                      << ". Using default 0.95.\n";
            memory_usage = 0.95;
        }
    }

    // 2. [极其重要] 在获取显存信息前，必须先切换到目标显卡的 CUDA 上下文
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        std::cerr << "[Error] Failed to set CUDA device " << device_id 
                  << ": " << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    size_t page_size = 2 * 1024 * 1024; // 2MB 
    size_t free_bytes = 0;
    size_t total_bytes = 0;

    // 3. 获取目标显卡的显存信息
    err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err != cudaSuccess) {
        std::cerr << "[Error] Failed to get CUDA memory info: " 
                  << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    // 4. 计算目标分配页数 (占据总显存的 95%)
    size_t target_bytes = static_cast<size_t>(total_bytes * memory_usage);
    int total_pages = static_cast<int>(target_bytes / page_size);

    if (total_pages <= 0) {
        std::cerr << "[Error] Calculated total pages is 0. Not enough GPU memory.\n";
        return -1;
    }
    if (target_bytes > free_bytes) {
        std::cerr << "[Error] Cannot allocate " << (memory_usage * 100) 
                << "% of total memory. Target: " << (target_bytes / (1024 * 1024)) 
                << " MB, but only " << (free_bytes / (1024 * 1024)) << " MB is free.\n";
        return -1;
    }

    // 5. 打印状态信息
    std::cout << "==========================================\n";
    std::cout << "[MemoryManager] Target Device    : " << device_id << "\n";
    std::cout << "[MemoryManager] Total GPU Memory : " << total_bytes / (1024 * 1024) << " MB\n";
    std::cout << "[MemoryManager] Free GPU Memory  : " << free_bytes / (1024 * 1024) << " MB\n";
    std::cout << "[MemoryManager] Target (" << memory_usage * 100 << "\%)     : " << target_bytes / (1024 * 1024) << " MB\n";
    std::cout << "[MemoryManager] Total Pages      : " << total_pages << "\n";
    std::cout << "==========================================\n";

    // 6. 启动内存管理器，传入计算好的总页数、页大小以及指定的 device_id
    try {
        MemoryManager manager(total_pages, page_size, device_id); 
        
        // 3. 将 while (true) 修改为检查全局标志
        while (keep_running.load()) { 
            std::this_thread::sleep_for(std::chrono::milliseconds(500)); 
        }
        
        std::cout << "\n[Info] Shutting down memory manager...\n";
    } catch (const std::exception& e) {
        std::cerr << "[Fatal Error] Manager crashed: " << e.what() << "\n";
        return -1;
    }
    
    return 0;
}
