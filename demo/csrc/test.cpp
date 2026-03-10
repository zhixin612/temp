#include <iostream>
#include <vector>
#include <atomic>
#include <thread>
#include <mutex>
#include <memory>
#include <deque>
#include <condition_variable>
#include <chrono>
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

// ==========================================
// 1. 最小化依赖宏与结构体
// ==========================================
#define DRIVER_CHECK(call) \
    do { \
        CUresult err = call; \
        if (err != CUDA_SUCCESS) { \
            const char* errStr; \
            cuGetErrorString(err, &errStr); \
            std::cerr << "CUDA Error code=" << err << " (" << errStr << ")\n"; \
            exit(1); \
        } \
    } while (0)

#define LOOP_SAFE_CALL(call) DRIVER_CHECK(call)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define LOGI(...) do { printf(__VA_ARGS__); printf("\n"); } while(0)

const size_t MAX_MAP_BATCH = 64;

enum class GTTaskType { SWITCH_TENSOR, MAP, UNMAP, ADDRESS_FREE };

struct TensorMeta {
    CUdeviceptr v_addr;
    size_t capacity;
    size_t head;         
    size_t sealed_page_idx;
    std::atomic<size_t> tail;         
    std::vector<int> mapped_page_ids; 
    std::atomic<bool> is_active;
    std::atomic<int> active_allocations; 
    std::atomic<size_t> unmapped_pages_count; 
    size_t target_unmap_count; 

    TensorMeta(size_t cap, size_t page_sz) 
        : v_addr(0), capacity(cap), head(0), sealed_page_idx(0), tail(0), 
          is_active(true), active_allocations(0), 
          unmapped_pages_count(0), target_unmap_count(0) {
        mapped_page_ids.resize(capacity / page_sz, -1);
    }
};

struct GTTask {
    GTTaskType type;
    std::shared_ptr<TensorMeta> tensor; 
    std::vector<int> page_ids; 
    std::vector<size_t> unmap_indices; 
};

class SpinlockQueue {
public:
    void push_back(const GTTask& task) {
        while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        q.push_back(task);
        lock.clear(std::memory_order_release);
    }
    void push_front(const GTTask& task) {
        while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        q.push_front(task);
        lock.clear(std::memory_order_release);
    }
    bool pop_front(GTTask& task) {
        while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
        if (q.empty()) {
            lock.clear(std::memory_order_release);
            return false;
        }
        task = std::move(q.front());
        q.pop_front();
        lock.clear(std::memory_order_release);
        return true;
    }
private:
    std::deque<GTTask> q;
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
};

class GTTaskPriorityQueue {
public:
    void submit(const GTTask& task) {
        if (task.type == GTTaskType::SWITCH_TENSOR) switch_q.push_back(task);
        else if (task.type == GTTaskType::MAP) map_q.push_back(task);
        else unmap_free_q.push_back(task);
    }
    void requeue_map(const GTTask& task) { map_q.push_front(task); }
    void requeue_unmap(const GTTask& task) { unmap_free_q.push_front(task); }
    bool pop_highest(GTTask& task) {
        if (switch_q.pop_front(task)) return true;
        if (map_q.pop_front(task)) return true;
        if (unmap_free_q.pop_front(task)) return true;
        return false;
    }
private:
    SpinlockQueue switch_q, map_q, unmap_free_q;
};

// 模拟的 Worker，只为了提供 getPageSize
class MockWorker {
public:
    size_t getPageSize() { return 2ULL * 1024 * 1024; } // 2MB
};

// ==========================================
// 2. 剥离出的独立测试类
// ==========================================
class StandaloneGTTester {
public:
    StandaloneGTTester(int num_pages) : worker(new MockWorker()), running(false) {
        DRIVER_CHECK(cuInit(0));
        CUdevice dev;
        DRIVER_CHECK(cuDeviceGet(&dev, 0));
        DRIVER_CHECK(cuCtxCreate(&primary_ctx, 0, dev));

        device = 0;
        virtual_size = (size_t)num_pages * worker->getPageSize() * 2; // 给够虚拟内存防止越界
        
        cached_handles.resize(num_pages);
        page_ref_counts.reset(new std::atomic<int>[num_pages]);

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;

        std::cout << "[初始化] 正在分配 " << num_pages << " 个 2MB 物理句柄...\n";
        for (int i = 0; i < num_pages; ++i) {
            DRIVER_CHECK(cuMemCreate(&cached_handles[i], worker->getPageSize(), &prop, 0));
            page_ref_counts[i].store(0);
        }
        
        auto tensor = std::make_shared<TensorMeta>(virtual_size, worker->getPageSize());
        DRIVER_CHECK(cuMemAddressReserve(&tensor->v_addr, virtual_size, 0, 0, 0));
        tensors.push_back(tensor);
        current_tensor = tensor;

        worker_fetch.store(0);
        pending_map_pages.store(0);
    }

    ~StandaloneGTTester() {
        if (running) stop();
        for (auto& t : tensors) {
            if (t->capacity > 0) cuMemAddressFree(t->v_addr, t->capacity);
        }
        for (auto h : cached_handles) cuMemRelease(h);
        cuCtxDestroy(primary_ctx);
        delete worker;
    }

    void start() {
        running.store(true);
        worker_thread = std::thread(&StandaloneGTTester::gt_worker_loop, this);
    }

    void stop() {
        running.store(false);
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit_task(const GTTask& task) {
        task_queue.submit(task);
    }

    void add_pending_map_pages(size_t count) {
        pending_map_pages.fetch_add(count, std::memory_order_release);
    }

private:
    // =============== 你原汁原味的后台代码 ===============
    void gt_worker_loop() {
        size_t map_job = 0, unmap_job = 0, last = 0;
        uint64_t total_map_time_ns = 0;
        uint64_t total_access_time_ns = 0;
        uint64_t total_mapped_pages_stats = 0;

        DRIVER_CHECK(cuCtxSetCurrent(primary_ctx));
        size_t page_sz = worker->getPageSize();
        // 记录当前正在map的tensor
        std::shared_ptr<TensorMeta> map_target = current_tensor;

        while (running.load(std::memory_order_acquire)) {
            // 恢复了打印逻辑，每完成100个任务打印一次状态和平均耗时
            if (map_job + unmap_job != last && (map_job + unmap_job) - last >= 100) {
                last = map_job + unmap_job;
                
                auto t = current_tensor;
                size_t current_tail = t->tail.load(std::memory_order_relaxed);
                size_t pending_pages = pending_map_pages.load(std::memory_order_relaxed);
                
                size_t current_head = t->head; 
                size_t remaining_virtual = t->capacity - current_head;

                // --- 新增：计算平均耗时 (微秒/页) ---
                double avg_map_time_us = 0.0;
                double avg_access_time_us = 0.0;
                if (total_mapped_pages_stats > 0) {
                    // 将纳秒转为微秒再除以页数
                    avg_map_time_us = (total_map_time_ns / 1000.0) / total_mapped_pages_stats;
                    avg_access_time_us = (total_access_time_ns / 1000.0) / total_mapped_pages_stats;
                }

                LOGI("map job: %zu, unmap job: %zu, worker fetch: %d | "
                     "H: %zu MB, T: %zu MB, PendingP: %zu | "
                     "Rem Virt: %zu MB | Avg Map Time: %.2f us/page | Avg Access Time: %.2f us/page", 
                     map_job, unmap_job, worker_fetch.load(),
                     current_head / (1024 * 1024), current_tail / (1024 * 1024), pending_pages,
                     remaining_virtual / (1024 * 1024),
                     avg_map_time_us, avg_access_time_us);
            }

            GTTask task;
            if (!task_queue.pop_highest(task)) {
                std::this_thread::yield();
                continue;
            }

            if (task.type == GTTaskType::SWITCH_TENSOR) {
                std::shared_ptr<TensorMeta> new_tensor;
                {
                    // 检测并创建新tensor
                    std::lock_guard<std::mutex> lock(gt_mutex);
                    auto it = std::find(tensors.begin(), tensors.end(), current_tensor);
                    
                    if (std::next(it) == tensors.end()) {
                        new_tensor = std::make_shared<TensorMeta>(virtual_size, page_sz);
                        DRIVER_CHECK(cuMemAddressReserve(&new_tensor->v_addr, virtual_size, 0, 0, 0));
                        tensors.push_back(new_tensor);
                    } else {
                        new_tensor = *std::next(it);
                    }

                    // 清理旧tensor上的句柄
                    current_tensor->is_active = false;
                    size_t final_mapped_pages = current_tensor->tail.load(std::memory_order_relaxed) / page_sz;
                    std::vector<int> pages_to_recycle;
                    std::vector<size_t> unmap_indices;
                    
                    // 把从 sealed_page_idx 开始直到物理映射终点（tail）的所有页面全部剥离
                    for (size_t i = current_tensor->sealed_page_idx; i < final_mapped_pages; ++i) {
                        int page_id = current_tensor->mapped_page_ids[i];
                        if (page_id != -1) {
                            if (page_ref_counts[page_id].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                pages_to_recycle.push_back(page_id);
                                unmap_indices.push_back(i);
                            }
                        }
                    }
                    current_tensor->sealed_page_idx = final_mapped_pages;
                    current_tensor->target_unmap_count = final_mapped_pages;
                    
                    if (!pages_to_recycle.empty()) {
                        GTTask unmap_task;
                        unmap_task.type = GTTaskType::UNMAP;
                        unmap_task.tensor = current_tensor;
                        unmap_task.unmap_indices = std::move(unmap_indices);
                        submit_task(unmap_task); 

                        size_t recycle_count = pages_to_recycle.size();
                        pending_map_pages.fetch_add(recycle_count, std::memory_order_release);
                        
                        for (size_t i = 0; i < recycle_count; i += MAX_MAP_BATCH) {
                            size_t chunk = std::min(MAX_MAP_BATCH, recycle_count - i);
                            GTTask mt;
                            mt.type = GTTaskType::MAP;
                            mt.page_ids = std::vector<int>(pages_to_recycle.begin() + i, pages_to_recycle.begin() + i + chunk);
                            submit_task(mt);
                        }
                    }
                    
                    if (current_tensor->unmapped_pages_count.load(std::memory_order_acquire) == current_tensor->target_unmap_count) {
                        GTTask free_task; 
                        free_task.type = GTTaskType::ADDRESS_FREE; 
                        free_task.tensor = current_tensor;
                        submit_task(free_task);
                    }
                }

                // 更新tensor，并唤醒
                {
                    std::lock_guard<std::mutex> cv_lock(switch_cv_mutex);
                    current_tensor = new_tensor;
                }
                map_target = current_tensor;

                switch_cv.notify_all();

            } else if (task.type == GTTaskType::MAP) {
                auto t = map_target;
                size_t current_tail = t->tail.load(std::memory_order_relaxed);
                size_t num_pages = task.page_ids.size();
                
                size_t allowed_pages = (t->capacity - current_tail) / page_sz;
                
                if (unlikely(allowed_pages == 0)) {
                    task_queue.requeue_map(task);
                    std::shared_ptr<TensorMeta> next_tensor;
                    {
                        std::lock_guard<std::mutex> lock(gt_mutex);
                        auto it = std::find(tensors.begin(), tensors.end(), map_target);
                        
                        if (it != tensors.end() && std::next(it) != tensors.end()) {
                            next_tensor = *std::next(it);
                        } else {
                            next_tensor = std::make_shared<TensorMeta>(virtual_size, page_sz);
                            DRIVER_CHECK(cuMemAddressReserve(&next_tensor->v_addr, virtual_size, 0, 0, 0));
                            tensors.push_back(next_tensor);
                        }
                    }
                    
                    map_target = next_tensor;
                    continue;
                }

                size_t pages_to_map = std::min(num_pages, allowed_pages);
                map_job += pages_to_map;
                
                // ==========================================
                // === 打点开始：包裹真正执行映射的 CUDA API ===
                // ==========================================
                auto map_start_time = std::chrono::high_resolution_clock::now();

                size_t offset = current_tail;
                size_t page_idx = current_tail / page_sz;

                for (size_t i = 0; i < pages_to_map; ++i) {
                    int page_id = task.page_ids[i];
                    
                    LOOP_SAFE_CALL(cuMemMap(t->v_addr + offset, page_sz, 0, cached_handles[page_id], 0));
                    
                    t->mapped_page_ids[page_idx] = page_id;
                    page_ref_counts[page_id].store(1, std::memory_order_relaxed);
                    
                    offset += page_sz;
                    page_idx++;
                }

                auto after_map_time = std::chrono::high_resolution_clock::now();

                CUmemAccessDesc accessDesc = {};
                accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                accessDesc.location.id = device;
                accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                LOOP_SAFE_CALL(cuMemSetAccess(t->v_addr + current_tail, pages_to_map * page_sz, &accessDesc, 1));
                auto end_time = std::chrono::high_resolution_clock::now();
                
                total_map_time_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(after_map_time - map_start_time).count();
                total_access_time_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - after_map_time).count();
                total_mapped_pages_stats += pages_to_map;
                // ==========================================
                // === 打点结束：累加总时间和映射的页数 ===
                // ==========================================
                
                t->tail.fetch_add(pages_to_map * page_sz, std::memory_order_release);
                pending_map_pages.fetch_sub(pages_to_map, std::memory_order_release);
                
                if (pages_to_map < num_pages) {
                    GTTask remainder;
                    remainder.type = GTTaskType::MAP;
                    remainder.page_ids = std::vector<int>(task.page_ids.begin() + pages_to_map, task.page_ids.end());
                    task_queue.requeue_map(remainder);
                }

            } else if (task.type == GTTaskType::UNMAP) {
                unmap_job += 1;
                // 普通 Tensor 的离散地址解绑
                auto t = task.tensor;
                
                // 【核心】只从尾部弹出一个 index 去解绑！
                size_t idx = task.unmap_indices.back();
                task.unmap_indices.pop_back();
                
                cuMemUnmap(t->v_addr + idx * page_sz, page_sz);
                
                // 如果这个任务里还有没解绑完的 index，塞回队列！
                if (!task.unmap_indices.empty()) {
                    task_queue.requeue_unmap(task);
                }
                
                // 全局进度只 +1
                size_t current_unmapped = t->unmapped_pages_count.fetch_add(1, std::memory_order_release) + 1;
                
                // 同样检查是否触发 ADDRESS_FREE
                if (!t->is_active && current_unmapped == t->target_unmap_count) {
                    GTTask free_task; 
                    free_task.type = GTTaskType::ADDRESS_FREE; 
                    free_task.tensor = t;
                    submit_task(free_task);
                }
                
            } else if (task.type == GTTaskType::ADDRESS_FREE) {
                // 普通 Tensor 的地址释放及元数据清理
                auto t = task.tensor;
                cuMemAddressFree(t->v_addr, t->capacity);
                
                std::lock_guard<std::mutex> lock(gt_mutex);
                tensors.erase(std::remove(tensors.begin(), tensors.end(), t), tensors.end());
            }
        }
    }
    // ====================================================

    MockWorker* worker;
    CUcontext primary_ctx;
    int device;
    size_t virtual_size;
    std::vector<CUmemGenericAllocationHandle> cached_handles;
    std::unique_ptr<std::atomic<int>[]> page_ref_counts;
    
    std::mutex gt_mutex;
    std::vector<std::shared_ptr<TensorMeta>> tensors;
    std::shared_ptr<TensorMeta> current_tensor;

    GTTaskPriorityQueue task_queue;
    std::atomic<size_t> pending_map_pages;
    std::atomic<int> worker_fetch;

    std::mutex switch_cv_mutex;
    std::condition_variable switch_cv;

    std::atomic<bool> running;
    std::thread worker_thread;
};

// ==========================================
// 3. 运行：提交 6000 个页的测试
// ==========================================
int main() {
    int total_pages = 60000;
    
    StandaloneGTTester tester(total_pages);
    
    std::cout << "[启动] 开启后台 gt_worker_loop 线程...\n";
    tester.start();

    // 提前更新 pending_map_pages 原子计数
    tester.add_pending_map_pages(total_pages);

    std::cout << "[任务提交] 正在按 64 批次发送 " << total_pages << " 个 MAP 任务...\n";
    for (int i = 0; i < total_pages; i += 64) {
        GTTask task;
        task.type = GTTaskType::MAP;
        int chunk = std::min(64, total_pages - i);
        for (int j = 0; j < chunk; ++j) {
            task.page_ids.push_back(i + j);
        }
        tester.submit_task(task);
    }
    std::cout << "[等待] 任务已全部塞入无锁队列，观察后台日志输出 (每 100 页打一次)...\n\n";

    // 等待足够长的时间让后台把 6000 个任务全处理完
    std::this_thread::sleep_for(std::chrono::seconds(5));

    std::cout << "\n[结束] 停止后台线程并清理...\n";
    tester.stop();

    return 0;
}