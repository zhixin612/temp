#include "include/worker.h"
#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <chrono>
#include <thread>
#include <atomic>
#include <csignal>

// Linux System Headers
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>

#include "include/utils.h"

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

// 辅助函数：解析配置字符串
std::vector<std::string> split_config(const std::string& s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) tokens.push_back(token);
    return tokens;
}

Worker::Worker(size_t page_sz, const std::string& id) 
    : pageSize(page_sz), identity(id), running(true), zmq_ctx(1) {
    
    // 忽略 SIGPIPE，防止 UDS 断开导致程序退出
    signal(SIGPIPE, SIG_IGN);

    // 初始化 CUDA 驱动环境
    DRIVER_CHECK(cuInit(0));
    
    CUcontext ctx;
    cuCtxGetCurrent(&ctx);
    if (!ctx) {
        CUdevice dev;
        cuDeviceGet(&dev, 0);
        cuCtxCreate(&ctx, 0, dev);
    }

    // 执行注册与资源连接
    connectToServer();
}

Worker::~Worker() {
    running.store(false);
    
    if (heartbeat_thread.joinable()) heartbeat_thread.join();
    if (pull_thread.joinable()) pull_thread.join();

    // 解除 3 个环形队列的映射
    auto unmap_shm = [](IpcUtils::SPSCRingBuffer* ptr) {
        if (ptr) munmap(ptr, sizeof(IpcUtils::SPSCRingBuffer));
    };
    unmap_shm(shm_alloc_res_from_mgr);
    unmap_shm(shm_free_req_to_mgr);
    unmap_shm(shm_alloc_req_to_mgr);

    // 解除位图映射
    // TODO:目前位图性能不佳，暂时没啥用，考虑后续删除
    if (shared_bitmap) {
        munmap(shared_bitmap, bitmap_size);
    }

    // 释放导入的 CUDA 句柄
    for (auto& handle : cached_handles) {
        cuMemRelease(handle);
    }

    zmq_ctx.close();
    LOGI("Worker %s successfully destroyed.", identity.c_str());
}

void Worker::connectToServer() {
    // 1. ZMQ 注册握手
    zmq::socket_t reg_socket(zmq_ctx, zmq::socket_type::req);
    reg_socket.connect("ipc:///tmp/kvcached_register_public.ipc");
    reg_socket.send(zmq::buffer(identity), zmq::send_flags::none);

    zmq::message_t reply;
    auto res = reg_socket.recv(reply, zmq::recv_flags::none);
    (void)res;
    std::string config = reply.to_string();
    
    // 解析: uds,alloc_res,free_req,alloc_req,bitmap,hb_ipc
    auto parts = split_config(config, ',');
    if (parts.size() < 6) throw std::runtime_error("Invalid config from Manager");

    std::string uds_path = parts[0];
    std::string hb_ipc_addr = parts[5];

    // 2. 映射 3 个共享内存队列 (增加错误检查)
    auto map_shm = [](const std::string& name) -> IpcUtils::SPSCRingBuffer* {
        int fd = shm_open(name.c_str(), O_RDWR, 0666);
        if (fd < 0) throw std::runtime_error("shm_open failed for " + name);
        
        void* ptr = mmap(0, sizeof(IpcUtils::SPSCRingBuffer), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed for " + name);
        return (IpcUtils::SPSCRingBuffer*)ptr;
    };

    try {
        shm_alloc_res_from_mgr = map_shm(parts[1]);
        shm_free_req_to_mgr = map_shm(parts[2]);
        shm_alloc_req_to_mgr = map_shm(parts[3]);
    } catch (const std::exception& e) {
        LOGE("SHM Mapping Error: %s", e.what());
        throw;
    }

    // 3. UDS 握手同步 FD 和页数
    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, uds_path.c_str(), sizeof(addr.sun_path) - 1);

    LOGI("Connecting to UDS: %s", uds_path.c_str());
    while (connect(sock, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        CPU_PAUSE(); // 等待 Manager 绑定
    }

    // 接收总页数
    if (!IpcUtils::receive_data(sock, &this->total_pages, sizeof(this->total_pages))) {
        throw std::runtime_error("Failed to receive total_pages");
    }
    
    // 接收所有 FDs
    std::vector<int> fds = IpcUtils::receive_fds(sock, this->total_pages);
    close(sock);

    // 4. 导入 CUDA 句柄 (增加 reserve 优化性能)
    cached_handles.clear();
    cached_handles.reserve(this->total_pages); 
    for (int i = 0; i < this->total_pages; ++i) {
        CUmemGenericAllocationHandle handle;
        DRIVER_CHECK(cuMemImportFromShareableHandle(&handle, (void*)(uintptr_t)fds[i], 
                      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        cached_handles.push_back(handle);
        close(fds[i]); 
    }

    // 5. 映射位图 (这是之前最容易崩的地方)
    this->bitmap_size = (this->total_pages + 7) / 8;
    int b_fd = shm_open(parts[4].c_str(), O_RDONLY, 0666);
    if (b_fd < 0) throw std::runtime_error("shm_open failed for bitmap: " + parts[4]);

    void* b_ptr = mmap(0, this->bitmap_size, PROT_READ, MAP_SHARED, b_fd, 0);
    close(b_fd);

    if (b_ptr == MAP_FAILED) throw std::runtime_error("mmap failed for bitmap");
    this->shared_bitmap = (uint8_t*)b_ptr;
    this->shm_bitmap_name = parts[4]; // 保存名字用于析构

    // 6. 启动异步线程
    heartbeat_thread = std::thread(&Worker::heartbeatLoop, this, hb_ipc_addr);
    pull_thread = std::thread(&Worker::pullAllocatedIdsLoop, this);
    
    LOGI("Worker connected. Total pages: %d, Bitmap size: %zu bytes", total_pages, bitmap_size);
}

std::vector<int> Worker::allocateIds(int num_pages) {
    if (num_pages <= 0) return {};

    std::vector<int> acquired_ids;
    acquired_ids.reserve(num_pages);

    // 零分配缓冲区
    static thread_local int temp_buffer[IpcUtils::SPSCRingBuffer::CAPACITY];

    // 第一阶段：本地缓存拉取
    size_t batch = std::min((size_t)num_pages, IpcUtils::SPSCRingBuffer::CAPACITY);
    size_t popped = available_handle_ids.try_dequeue_bulk(temp_buffer, batch);
    if (popped > 0) {
        acquired_ids.insert(acquired_ids.end(), temp_buffer, temp_buffer + popped);
    }

    // 第二阶段：向 Manager 申请缺少的页
    if (acquired_ids.size() < (size_t)num_pages) {
        int missing = num_pages - acquired_ids.size();
        
        // 压入请求队列
        while (!shm_alloc_req_to_mgr->push(missing)) {
            CPU_PAUSE();
        }

        auto start_wait = std::chrono::steady_clock::now();
        while (acquired_ids.size() < (size_t)num_pages) {
            AllocResponse header;
            size_t header_ints = sizeof(AllocResponse) / sizeof(int);
            
            if (shm_alloc_res_from_mgr->pop_bulk((int*)&header, header_ints)) {
                if (header.mode == AllocMode::ID_LIST) {
                    size_t to_fetch = header.count;
                    size_t fetched = 0;
                    while (fetched < to_fetch) {
                        size_t fetch_batch = std::min(to_fetch - fetched, IpcUtils::SPSCRingBuffer::CAPACITY);
                        size_t n = shm_alloc_res_from_mgr->pop_bulk(temp_buffer, fetch_batch);
                        acquired_ids.insert(acquired_ids.end(), temp_buffer, temp_buffer + n);
                        fetched += n;
                        if (n == 0) CPU_PAUSE();
                    }
                    // acquired_ids.insert(acquired_ids.end(), temp_buffer, temp_buffer + to_fetch);
                } else if (header.mode == AllocMode::BITMAP) {
                    // [Image of bitmap scanning using ctz instruction]
                    if (this->shared_bitmap == nullptr) {
                        throw std::runtime_error("Critical: shared_bitmap is NULL during BITMAP mode!");
                    }
                    uint64_t* bitmap_u64 = (uint64_t*)this->shared_bitmap;
                    size_t u64_cnt = (this->total_pages + 63) / 64;
                    for (size_t i = 0; i < u64_cnt; ++i) {
                        uint64_t word = bitmap_u64[i];
                        while (word != 0) {
                            int bit_idx = __builtin_ctzll(word);
                            acquired_ids.push_back(i * 64 + bit_idx);
                            word &= (word - 1);
                        }
                    }
                }
            } else {
                CPU_PAUSE();
                if (std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - start_wait).count() > 5) break;
            }
        }
    }

    if (acquired_ids.size() < (size_t)num_pages) throw std::runtime_error("OOM");
    return acquired_ids;
}

void Worker::releasePagesById(const std::vector<int>& ids) {
    if (ids.empty()) return;
    size_t sent = 0;
    while (running.load() && sent < ids.size()) {
        size_t pushed = shm_free_req_to_mgr->push_bulk(ids.data() + sent, ids.size() - sent);
        sent += pushed;
        if (pushed == 0) CPU_PAUSE();
    }
}

void Worker::pullAllocatedIdsLoop() {
    std::vector<int> buffer(1024);
    while (running.load()) {
        // 此线程负责后台静默接收 Manager 主动推过来的“预分配”页（如果有的话）
        // 正常 allocateIds 逻辑会主动 pop。此处主要处理异步通知。
        CPU_PAUSE(); 
    }
}

void Worker::heartbeatLoop(const std::string& endpoint) {
    zmq::socket_t hb_sock(zmq_ctx, zmq::socket_type::req);
    hb_sock.connect(endpoint);
    hb_sock.set(zmq::sockopt::linger, 0);
    hb_sock.set(zmq::sockopt::sndtimeo, 2000);
    hb_sock.set(zmq::sockopt::rcvtimeo, 2000);

    while (running.load()) {
        try {
            hb_sock.send(zmq::buffer("PING"), zmq::send_flags::none);
            zmq::message_t reply;
            auto res_hb = hb_sock.recv(reply, zmq::recv_flags::none);
            (void)res_hb;
        } catch (...) {}
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
}

#ifdef WORKER_TEST_MAIN
#include <iomanip>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: ./worker_latency_test <worker_id>" << std::endl;
        return 1;
    }

    try {
        // 1. 初始化 Worker (2MB page size)
        // 注意：构造函数内部会调用 connectToServer 完成所有 SHM 和位图映射
        auto start = std::chrono::high_resolution_clock::now();
        Worker worker(2 * 1024 * 1024, argv[1]);
        auto end = std::chrono::high_resolution_clock::now();

        std::cout << "\n[SUCCESS] Worker " << argv[1] << " ready. Cost " << std::chrono::duration<double, std::micro>(end - start).count() / 1000.0 
            << "ms. Starting Hybrid Mode Latency Test..." << std::endl;
        
        // 测试量级：涵盖了极小 Batch、临界点、以及 40000 页的超大 Batch
        std::vector<int> request_sizes = {1, 10, 50, 100, 512, 1000, 10000, 40000};

        std::cout << std::string(80, '-') << std::endl;
        printf("%-15s %-15s %-15s %-15s %-15s\n", "Request Pages", "Mode", "Avg(us)", "Min(us)", "Max(us)");
        std::cout << std::string(80, '-') << std::endl;

        for (int size : request_sizes) {
            std::vector<double> latencies;
            const int iterations = 100; // 每组跑 100 次取平均

            for (int i = 0; i < iterations; ++i) {
                std::vector<int> ids;
                
                // --- 韧性申请逻辑：解决异步回收导致的临时 OOM ---
                int retry_count = 0;
                while (true) {
                    try {
                        auto start = std::chrono::high_resolution_clock::now();
                        ids = worker.allocateIds(size);
                        auto end = std::chrono::high_resolution_clock::now();
                        
                        latencies.push_back(std::chrono::duration<double, std::micro>(end - start).count());
                        break; // 申请成功，跳出重试循环
                    } catch (const std::exception& e) {
                        if (++retry_count > 10) {
                            std::cerr << "\n[FATAL] OOM after 10 retries at size " << size << std::endl;
                            throw; 
                        }
                        // 如果池子暂时空了，等 50ms 让 Manager 的 IO 线程回收一下
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                }
                
                // 立即释放
                worker.releasePagesById(ids);
                
                // 自适应等待：Batch 越大，给 Manager 回收的时间越多
                if (size > 512) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }

            // --- 统计数据 ---
            double sum = 0, min_l = latencies[0], max_l = latencies[0];
            for (double l : latencies) {
                sum += l;
                if (l < min_l) min_l = l;
                if (l > max_l) max_l = l;
            }

            // const char* mode_str = (size <= 512) ? "ID_LIST" : "BITMAP";
            const char* mode_str = "ID_LIST";
            printf("%-15d %-15s %-15.2f %-15.2f %-15.2f\n", 
                   size, mode_str, sum / iterations, min_l, max_l);
        }
        
        std::cout << std::string(80, '-') << std::endl;
        std::cout << "Test completed successfully." << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] Test failed with exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
#endif