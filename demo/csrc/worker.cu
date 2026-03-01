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

std::vector<std::string> split_config(const std::string& s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) tokens.push_back(token);
    return tokens;
}

Worker::Worker(size_t page_sz, const std::string& id) 
    : pageSize(page_sz), identity(id), running(true), zmq_ctx(1) {
    
    signal(SIGPIPE, SIG_IGN);

    DRIVER_CHECK(cuInit(0));
    
    CUcontext ctx;
    cuCtxGetCurrent(&ctx);
    if (!ctx) {
        CUdevice dev;
        cuDeviceGet(&dev, 0);
        cuCtxCreate(&ctx, 0, dev);
    }

    connectToServer();
}

Worker::~Worker() {
    running.store(false);
    
    if (heartbeat_thread.joinable()) heartbeat_thread.join();
    if (pull_thread.joinable()) pull_thread.join();

    auto unmap_shm = [](IpcUtils::SPSCRingBuffer* ptr) {
        if (ptr) munmap(ptr, sizeof(IpcUtils::SPSCRingBuffer));
    };
    unmap_shm(shm_alloc_res_from_mgr);
    unmap_shm(shm_free_req_to_mgr);
    unmap_shm(shm_alloc_req_to_mgr);

    if (shared_bitmap) {
        munmap(shared_bitmap, bitmap_size);
    }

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
    
    auto parts = split_config(config, ',');
    if (parts.size() < 6) throw std::runtime_error("Invalid config from Manager");

    std::string uds_path = parts[0];
    std::string hb_ipc_addr = parts[5];

    // 2. 映射 3 个共享内存队列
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
        CPU_PAUSE(); 
    }

    if (!IpcUtils::receive_data(sock, &this->total_pages, sizeof(this->total_pages))) {
        throw std::runtime_error("Failed to receive total_pages");
    }
    
    std::vector<int> fds = IpcUtils::receive_fds(sock, this->total_pages);
    close(sock);

    // 4. 导入 CUDA 句柄
    cached_handles.clear();
    cached_handles.reserve(this->total_pages); 
    for (int i = 0; i < this->total_pages; ++i) {
        CUmemGenericAllocationHandle handle;
        DRIVER_CHECK(cuMemImportFromShareableHandle(&handle, (void*)(uintptr_t)fds[i], 
                      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        cached_handles.push_back(handle);
        close(fds[i]); 
    }

    // 5. 映射位图
    this->bitmap_size = (this->total_pages + 7) / 8;
    int b_fd = shm_open(parts[4].c_str(), O_RDONLY, 0666);
    if (b_fd < 0) throw std::runtime_error("shm_open failed for bitmap: " + parts[4]);

    void* b_ptr = mmap(0, this->bitmap_size, PROT_READ, MAP_SHARED, b_fd, 0);
    close(b_fd);

    if (b_ptr == MAP_FAILED) throw std::runtime_error("mmap failed for bitmap");
    this->shared_bitmap = (uint8_t*)b_ptr;
    this->shm_bitmap_name = parts[4]; 

    // 6. 启动异步线程
    heartbeat_thread = std::thread(&Worker::heartbeatLoop, this, hb_ipc_addr);
    pull_thread = std::thread(&Worker::pullAllocatedIdsLoop, this);
    
    LOGI("Worker connected. Total pages: %d, Bitmap size: %zu bytes", total_pages, bitmap_size);
}

// ---------------------------------------------------------
// 新增与补全的功能实现
// ---------------------------------------------------------

void Worker::requestPages(int num_pages) {
    if (num_pages <= 0) return;
    // 只负责向请求队列推入需要的页数，不阻塞等待分配结果
    while (!shm_alloc_req_to_mgr->push(num_pages)) {
        CPU_PAUSE();
    }
}

void Worker::pullAllocatedIdsLoop() {
    static thread_local int temp_buffer[IpcUtils::SPSCRingBuffer::CAPACITY];

    while (running.load()) {
        AllocResponse header;
        static_assert(sizeof(AllocResponse) == sizeof(int) * 2, "AllocResponse size mismatch! Must be exactly 2 ints.");
        size_t header_ints = sizeof(AllocResponse) / sizeof(int);

        // 尝试从 Manager 读取分配响应
        if (shm_alloc_res_from_mgr->pop_bulk((int*)&header, header_ints)) {
            if (header.mode == AllocMode::ID_LIST) {
                size_t to_fetch = header.count;
                size_t fetched = 0;
                while (fetched < to_fetch) {
                    size_t fetch_batch = std::min(to_fetch - fetched, IpcUtils::SPSCRingBuffer::CAPACITY);
                    size_t n = shm_alloc_res_from_mgr->pop_bulk(temp_buffer, fetch_batch);
                    if (n > 0) {
                        // 将拿到的 ID 推入本地无锁队列
                        available_handle_ids.enqueue_bulk(temp_buffer, n);
                        fetched += n;
                    } else {
                        CPU_PAUSE();
                    }
                }
            } 
            // bitmap的代码逻辑没有检查，打算后续删除bitmap的逻辑
            else if (header.mode == AllocMode::BITMAP) {
                if (this->shared_bitmap == nullptr) {
                    LOGE("Critical: shared_bitmap is NULL during BITMAP mode!");
                    continue;
                }
                uint64_t* bitmap_u64 = (uint64_t*)this->shared_bitmap;
                size_t u64_cnt = (this->total_pages + 63) / 64;
                std::vector<int> batch_ids;
                
                for (size_t i = 0; i < u64_cnt; ++i) {
                    uint64_t word = bitmap_u64[i];
                    while (word != 0) {
                        int bit_idx = __builtin_ctzll(word);
                        batch_ids.push_back(i * 64 + bit_idx);
                        word &= (word - 1);
                    }
                }
                if (!batch_ids.empty()) {
                    available_handle_ids.enqueue_bulk(batch_ids.data(), batch_ids.size());
                }
            }
        } else {
            // 如果队列空了，退让 CPU
            CPU_PAUSE(); 
        }
    }
}

// 尝试返回一定数量的 handle，但不保证返回指定数量
PageBatch Worker::tryGetHandles(int num_pages) {
    if (num_pages <= 0) return {};

    PageBatch batch;
    
    // 1. 预分配足够的空间来接收 ID
    batch.ids.resize(num_pages);

    // 2. 核心优化：直接让队列把 ID 写进 batch.ids 的内存中，实现 ID 的【零拷贝】！
    size_t popped = available_handle_ids.try_dequeue_bulk(batch.ids.data(), num_pages);

    if (popped == 0) {
        return {}; // 没拿到，返回空 Batch
    }

    // 3. 将 ids 向量收缩到实际取出的数量 (resize 变小几乎是零开销，只是改个内部指针)
    batch.ids.resize(popped);
    
    // 4. 分配 handles 向量的空间
    batch.handles.resize(popped);

    // 5. 仅需一层极度精简的 for 循环来查表映射 Handle
    for (size_t i = 0; i < popped; ++i) {
        batch.handles[i] = cached_handles[batch.ids[i]];
    }

    return batch;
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
#include <mutex> // 新增，为了使用 std::mutex

// 模拟外层管理类的互斥锁
std::mutex g_alloc_mutex;

// 模拟外层类的同步获取方法
PageBatch blockingGetPages(Worker& worker, int num_pages) {
    if (num_pages <= 0) return {};

    PageBatch result;
    result.ids.reserve(num_pages);
    result.handles.reserve(num_pages);

    std::lock_guard<std::mutex> lock(g_alloc_mutex);
    worker.requestPages(num_pages);

    int remaining = num_pages;
    while (remaining > 0) {
        PageBatch batch = worker.tryGetHandles(remaining);
        if (!batch.empty()) {
            // 分别拼接 IDs 和 Handles
            result.ids.insert(result.ids.end(), batch.ids.begin(), batch.ids.end());
            result.handles.insert(result.handles.end(), batch.handles.begin(), batch.handles.end());
            remaining -= batch.size();
        } else {
            CPU_PAUSE(); 
        }
    }

    return result;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: ./worker_latency_test <worker_id>" << std::endl;
        return 1;
    }

    try {
        auto start = std::chrono::high_resolution_clock::now();
        Worker worker(2 * 1024 * 1024, argv[1]);
        auto end = std::chrono::high_resolution_clock::now();

        std::cout << "\n[SUCCESS] Worker " << argv[1] << " ready. Cost " << std::chrono::duration<double, std::micro>(end - start).count() / 1000.0 
            << "ms. Starting Asynchronous Mode Latency Test..." << std::endl;
        
        std::vector<int> request_sizes = {1, 10, 50, 100, 512, 1000, 10000, 40000};

        std::cout << std::string(80, '-') << std::endl;
        printf("%-15s %-15s %-15s %-15s %-15s\n", "Request Pages", "Mode", "Avg(us)", "Min(us)", "Max(us)");
        std::cout << std::string(80, '-') << std::endl;

        for (int size : request_sizes) {
            std::vector<double> latencies;
            const int iterations = 100; 

            for (int i = 0; i < iterations; ++i) {
                // --- 异步测试逻辑修改 ---
                auto start = std::chrono::high_resolution_clock::now();
                
                // 直接调用模拟的外层阻塞函数，它包含了 requestPages 和 循环 tryGetHandles
                PageBatch pages = blockingGetPages(worker, size);
                
                auto end = std::chrono::high_resolution_clock::now();
                latencies.push_back(std::chrono::duration<double, std::micro>(end - start).count());
                
                // 3. 提取出 ID 进行释放
                std::vector<int> ids = pages.ids;
                worker.releasePagesById(ids);
                
                // 自适应等待，让 Manager 有喘息时间回收
                if (size > 512) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }

            double sum = 0, min_l = latencies[0], max_l = latencies[0];
            for (double l : latencies) {
                sum += l;
                if (l < min_l) min_l = l;
                if (l > max_l) max_l = l;
            }

            const char* mode_str = "ASYNC_PULL";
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