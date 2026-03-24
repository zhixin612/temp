#include "include/worker.h"
#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>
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

std::vector<std::string> split_config(const std::string& s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) tokens.push_back(token);
    return tokens;
}

Worker::Worker(
    size_t page_sz, 
    const std::string& id, 
    int physical_device_id,
    int device_id
) 
    : pageSize(page_sz), 
      identity(id), 
      running(true), 
      zmq_ctx(1),
      physical_device(physical_device_id),
      device(device_id) 
{
    
    signal(SIGPIPE, SIG_IGN);

    DRIVER_CHECK(cuInit(0));
    
    CUcontext ctx;
    cuCtxGetCurrent(&ctx);
    if (!ctx) {
        cuDevicePrimaryCtxRetain(&ctx, device); 
        cuCtxSetCurrent(ctx);
    }

    // 内部使用 (物理 ID) 去连 ZMQ 和 UDS
    connectToServer(physical_device_id);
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

    for (auto& handle : cached_handles) {
        cuMemRelease(handle);
    }

    zmq_ctx.close();
    LOGI("Worker %s successfully destroyed.", identity.c_str());
}

void Worker::connectToServer(int physical_device) {
    // 1. ZMQ 注册握手
    zmq::socket_t reg_socket(zmq_ctx, zmq::socket_type::req);
    
    // 设置接收超时时间为 3000 毫秒 (3秒)
    reg_socket.set(zmq::sockopt::linger, 0);
    reg_socket.set(zmq::sockopt::rcvtimeo, 3000); 

    std::string endpoint = "ipc:///tmp/kvcached_register_public_device" 
        + std::to_string(physical_device) + ".ipc";
    reg_socket.connect(endpoint);
    reg_socket.send(zmq::buffer(identity), zmq::send_flags::none);

    zmq::message_t reply;
    // recv 此时受超时控制。如果 3 秒内没收到回复，res 将为空。
    auto res = reg_socket.recv(reply, zmq::recv_flags::none);
    
    // 检查是否超时并抛出异常
    if (!res) {
        throw std::runtime_error("[Worker Error] Registration timeout! Server not running on device " + std::to_string(physical_device));
    }
    
    std::string config = reply.to_string();
    
    auto parts = split_config(config, ',');
    if (parts.size() < 5) throw std::runtime_error("Invalid config from Manager");

    std::string uds_path = parts[0];
    std::string hb_ipc_addr = parts[4];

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

    // start heartbeat_thread, prevent fd import costs too much time to timeout 
    heartbeat_thread = std::thread(&Worker::heartbeatLoop, this, hb_ipc_addr);

    // 3. UDS 握手同步 FD 和页数
    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, uds_path.c_str(), sizeof(addr.sun_path) - 1);

    LOGI("Connecting to UDS: %s", uds_path.c_str());
    unsigned connect_idle = 1;
    while (connect(sock, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        cpu_idle_backoff(connect_idle);
    }
    LOGI("Connecting to UDS: %s successfully. Start to receive fds.", uds_path.c_str());

    if (!IpcUtils::receive_data(sock, &this->total_pages, sizeof(this->total_pages))) {
        throw std::runtime_error("Failed to receive total_pages");
    }
    
    std::vector<int> fds = IpcUtils::receive_fds(sock, this->total_pages);
    close(sock);
    LOGI("Received all %zu fds, start to import all handles.", fds.size());

    auto st = std::chrono::high_resolution_clock::now();

    // 4. 导入 CUDA 句柄
    cached_handles.clear();
    cached_handles.reserve(this->total_pages); 

    int bar_width = 50; // 进度条的宽度
    int update_interval = std::max(1, this->total_pages / 100); // 避免频繁 IO，每 1% 更新一次

    for (int i = 0; i < this->total_pages; ++i) {
        CUmemGenericAllocationHandle handle;
        DRIVER_CHECK(cuMemImportFromShareableHandle(&handle, (void*)(uintptr_t)fds[i], 
                    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        cached_handles.push_back(handle);
        close(fds[i]); 

        // 打印进度条和速率
        if ((i + 1) % update_interval == 0 || i == this->total_pages - 1) {
            float progress = static_cast<float>(i + 1) / this->total_pages;
            int pos = static_cast<int>(bar_width * progress);
            
            auto now = std::chrono::high_resolution_clock::now();
            double elapsed_sec = std::chrono::duration<double>(now - st).count();
            double rate = (i + 1) / elapsed_sec; // 计算速率 (handles/s)

            std::cout << "\r[";
            for (int j = 0; j < bar_width; ++j) {
                if (j < pos) std::cout << "=";
                else if (j == pos) std::cout << ">";
                else std::cout << " ";
            }
            std::cout << "] " << static_cast<int>(progress * 100.0) << "% | "
                    << std::fixed << std::setprecision(2) << rate << " it/s";
            std::cout.flush();
        }
    }
    std::cout << std::endl; // 进度条结束后换行

    auto ed = std::chrono::high_resolution_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(ed - st).count();

    // 6. 启动异步线程
    LOGI("Start async pull_thread to get handles.");
    pull_thread = std::thread(&Worker::pullAllocatedIdsLoop, this);

    LOGI("Worker connected. Total pages: %d. Import all handles cost %ld us", total_pages, elapsed);
}

void Worker::requestPages(int num_pages) {
    if (num_pages <= 0) return;
    // 只负责向请求队列推入需要的页数，不阻塞等待分配结果
    unsigned idle_rounds = 1;
    while (!shm_alloc_req_to_mgr->push(num_pages)) {
        cpu_idle_backoff(idle_rounds);
    }
}

void Worker::pullAllocatedIdsLoop() {
    static thread_local int temp_buffer[IpcUtils::SPSCRingBuffer::CAPACITY];
    unsigned idle_rounds = 1;

    while (running.load()) {
        AllocResponse header;
        static_assert(sizeof(AllocResponse) == sizeof(int) * 2, "AllocResponse size mismatch! Must be exactly 2 ints.");
        size_t header_ints = sizeof(AllocResponse) / sizeof(int);

        // 尝试从 Manager 读取分配响应
        if (shm_alloc_res_from_mgr->pop_bulk((int*)&header, header_ints) == header_ints) {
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
                        cpu_idle_reset(idle_rounds);
                    } else {
                        cpu_idle_backoff(idle_rounds);
                    }
                }
            } 
        } else {
            // 如果队列空了，退让 CPU
            cpu_idle_backoff(idle_rounds); 
        }
    }
}

// 尝试返回一定数量的 handle，但不保证返回指定数量
size_t Worker::tryGetHandles(int num_pages, int* out_ptr) {
    if (num_pages <= 0 || !out_ptr) return 0;
    
    size_t total_collected = 0;
    size_t target_num = static_cast<size_t>(num_pages);
    
    // 记录上一次成功提取到数据的时间
    auto last_increase_time = std::chrono::steady_clock::now();
    unsigned idle_rounds = 1;

    while (total_collected < target_num) {
        size_t needed = target_num - total_collected;
        size_t fetched = available_handle_ids.try_dequeue_bulk(out_ptr + total_collected, needed);

        if (fetched > 0) {
            total_collected += fetched;
            
            // 1. 达到了数量，直接返回
            if (total_collected >= target_num) {
                break; 
            }
            
            // 数量有增加，重置超时计时器
            last_increase_time = std::chrono::steady_clock::now();
            cpu_idle_reset(idle_rounds);
        } else {
            // 没有提取到数据，检查时间
            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(now - last_increase_time).count();
            
            // 2. 连续 5ms 没有数量增加，返回当前有的
            if (elapsed >= 10000) {
                break;
            }
            cpu_idle_backoff(idle_rounds);
        }
    }
    
    return total_collected;
}

void Worker::releasePagesById(const std::vector<int>& ids) {
    if (ids.empty()) return;
    size_t sent = 0;
    unsigned idle_rounds = 1;
    while (running.load() && sent < ids.size()) {
        size_t pushed = shm_free_req_to_mgr->push_bulk(ids.data() + sent, ids.size() - sent);
        sent += pushed;
        if (pushed == 0) {
            cpu_idle_backoff(idle_rounds);
        } else {
            cpu_idle_reset(idle_rounds);
        }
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

    try {
        hb_sock.send(zmq::buffer("BYE"), zmq::send_flags::none);
        zmq::message_t reply;
        auto res_hb = hb_sock.recv(reply, zmq::recv_flags::none);
        (void)res_hb;
    } catch (...) {}
}

#ifdef WORKER_TEST_MAIN
#include <iomanip>
#include <mutex>

int main() {

    try {
        // 1. 初始化 CUDA Driver API 和 Context
        DRIVER_CHECK(cuInit(0));
        CUdevice dev;
        int logical_device = 7; // 测试默认使用设备 0
        DRIVER_CHECK(cuDeviceGet(&dev, logical_device));
        CUcontext ctx;
        DRIVER_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
        DRIVER_CHECK(cuCtxSetCurrent(ctx));

        auto start_w = std::chrono::high_resolution_clock::now();
        size_t page_size = 2ULL * 1024 * 1024; // 2MB
        Worker worker(page_size, "fsdafsd", logical_device);
        auto end_w = std::chrono::high_resolution_clock::now();

        std::cout << "\n[SUCCESS] Worker " << "fsdafsd" << " ready. Cost " 
                  << std::chrono::duration<double, std::milli>(end_w - start_w).count() 
                  << " ms." << std::endl;
        
        // =========================================================
        // 2. 申请 256GB 的虚拟显存空间
        // =========================================================
        size_t virtual_size = 256ULL * 1024 * 1024 * 1024; // 256 GB
        CUdeviceptr d_ptr = 0;
        DRIVER_CHECK(cuMemAddressReserve(&d_ptr, virtual_size, 0, 0, 0));
        std::cout << "[INFO] Reserved 256GB Virtual Memory at 0x" << std::hex << d_ptr << std::dec << std::endl;

        // =========================================================
        // 3. 从 Manager 获取 64 个物理页句柄
        // =========================================================
        int num_pages = 64 * 100;
        std::vector<int> page_ids(num_pages);
        
        std::cout << "[INFO] Requesting " << num_pages << " pages from Manager..." << std::flush;
        worker.requestPages(num_pages);
        
        int fetched = 0;
        while (fetched < num_pages) {
            fetched += worker.tryGetHandles(num_pages - fetched, page_ids.data() + fetched);
            if (fetched < num_pages) CPU_PAUSE();
        }
        std::cout << " Done!" << std::endl;

        // 获取底层所有已导入的 CUDA 句柄数组引用
        const auto& cached_handles = worker.getCachedHandles();

        // 准备访问权限描述符
        CUmemAccessDesc accessDesc;
        accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        accessDesc.location.id = logical_device; 
        accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        // =========================================================
        // 4. 核心性能测试: Map & SetAccess 循环
        // =========================================================
        int iterations = 100; // 测试 1000 次取平均
        std::vector<double> latencies;
        latencies.reserve(iterations);

        std::cout << "\n[INFO] Starting Latency Benchmark for " << 64 << " pages Map & SetAccess (" << iterations << " iterations)...\n";
        
        for (int i = 0; i < iterations; ++i) {
            
            // 连续映射并赋予读写权限
            for (int j = 0; j < 64; ++j) {    
                cuMemMap(d_ptr + i * page_size * 64 + j * page_size, page_size, 0, cached_handles[page_ids[i * 64 + j]], 0);
                cuMemSetAccess(d_ptr + page_size * 64 * i + j * page_size, page_size, &accessDesc, 1);
   
            }
        }

        // =========================================================
        // 5. 资源清理
        // =========================================================

        for (int i = 0; i < iterations; ++i) {
            for (int j = 0; j < 64; ++j) {
                DRIVER_CHECK(cuMemUnmap(d_ptr + i * page_size * 64 + j * page_size, page_size));
            }
        }
        std::cout << "\n[INFO] Cleaning up VMM and returning pages..." << std::endl;
        worker.releasePagesById(page_ids);
        DRIVER_CHECK(cuMemAddressFree(d_ptr, virtual_size));
        
        std::cout << "[SUCCESS] Test completed." << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] Test failed with exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
#endif
