#include "include/global_tensor.h"
#include <stdexcept>
#include <algorithm>

GlobalTensor::GlobalTensor(Worker* w,
                           const std::vector<CUmemGenericAllocationHandle>& handles, 
                           int dev, 
                           size_t v_size)
    : worker(w),
      cached_handles(handles),
      device(dev), 
      virtual_size(v_size), 
      running(true), 
      pending_map_pages(0) {
    
    cuCtxGetCurrent(&primary_ctx);

    page_ref_counts.reset(new std::atomic<int>[handles.size()]);
    for(size_t i = 0; i < handles.size(); ++i) {
        page_ref_counts[i].store(0, std::memory_order_relaxed);
    }
    
    auto tensor = std::make_shared<TensorMeta>(virtual_size, worker->getPageSize());
    DRIVER_CHECK(cuMemAddressReserve(&tensor->v_addr, virtual_size, 0, 0, 0));
    tensors.push_back(tensor);
    current_tensor = tensor;

    worker_fetch.store(0);

    worker_thread = std::thread(&GlobalTensor::gt_worker_loop, this);

    pthread_t native_handle = worker_thread.native_handle();

    // 设置为实时优先级 (SCHED_FIFO)
    sched_param param;
    param.sched_priority = 80; // 范围通常是 1-99，越高越牛。给个 30 就足够秒杀普通线程了
    
    int ret = pthread_setschedparam(native_handle, SCHED_FIFO, &param);
    if (ret != 0) {
        // 注意：设置实时优先级通常需要 root 权限或者配置了 CAP_SYS_NICE 特权
        std::cerr << "[Warning] Failed to set high priority for GT worker thread. Running with normal priority." << std::endl;
    } else {
        std::cout << "[Info] GT worker thread elevated to SCHED_FIFO priority." << std::endl;
    }
}

GlobalTensor::~GlobalTensor() {
    // 1. 停止后台线程，唤醒所有挂起的前端线程
    running.store(false, std::memory_order_release);
    switch_cv.notify_all();
    if (worker_thread.joinable()) worker_thread.join();

    // 2. 尝试绑定 CUDA 上下文，如果已析构直接安全退出
    CUresult res = cuCtxSetCurrent(primary_ctx);
    if (res == CUDA_ERROR_DEINITIALIZED) return;

    size_t page_sz = worker->getPageSize();
    
    // 【核心设计】：用于全局去重，防止循环回收的句柄被双重 free
    std::vector<bool> handle_recycled(cached_handles.size(), false);
    std::vector<int> final_recycle_ids;

    auto mark_and_recycle = [&](int id) {
        if (id >= 0 && id < cached_handles.size() && !handle_recycled[id]) {
            handle_recycled[id] = true;
            final_recycle_ids.push_back(id);
        }
    };

    // 3. 清空残留的任务队列
    GTTask task;
    while (task_queue.pop_highest(task)) {
        if (task.type == GTTaskType::MAP) {
            // 拦截还没来得及映射的“库存”物理句柄
            for (int id : task.page_ids) {
                mark_and_recycle(id);
            }
        }
    }

    // 4. 清理所有现存的 Tensor 结构
    std::lock_guard<std::mutex> lock(gt_mutex);
    for (auto& tensor : tensors) {
        size_t mapped_pages = tensor->tail.load(std::memory_order_acquire) / page_sz;
        
        for (size_t i = 0; i < mapped_pages; ++i) {
            int id = tensor->mapped_page_ids[i];
            if (id != -1) {
                mark_and_recycle(id);
                // 尝试解绑物理页。
                // 注意：这里可能会报 CUDA_ERROR_NOT_MAPPED（因为可能已经被后台 UNMAP 任务解绑过了）
                // 这是符合预期的，所以我们直接忽略错误，只有遇到 DEINITIALIZED 才退出
                res = cuMemUnmap(tensor->v_addr + i * page_sz, page_sz);
                if (res == CUDA_ERROR_DEINITIALIZED) return;
            }
        }
        
        if (tensor->capacity > 0) {
            res = cuMemAddressFree(tensor->v_addr, tensor->capacity);
            if (res == CUDA_ERROR_DEINITIALIZED) return;
        }
    }
    
    // 5. 统一、安全地将去重后的物理句柄归还给 Worker
    if (!final_recycle_ids.empty()) {
        worker->recycleHandleIds(final_recycle_ids);
    }
    tensors.clear();
}

void GlobalTensor::submit_task(const GTTask& task) {
    task_queue.submit(task);
}

void GlobalTensor::add_pending_map_pages(size_t count) {
    pending_map_pages.fetch_add(count, std::memory_order_release);
}

void* GlobalTensor::malloc(size_t size, cudaStream_t stream, std::vector<int>& out_page_ids) {
    size_t alignment = 512;
    size_t page_sz = worker->getPageSize();
    
    while (true) {
        auto tensor = current_tensor;
        size_t aligned_head = (tensor->head + alignment - 1) & ~(alignment - 1);
        size_t new_head = aligned_head + size;
        
        // 1. 张量容量耗尽，触发并阻塞等待切换
        if (unlikely(new_head > tensor->capacity)) {
            GTTask switch_task; 
            switch_task.type = GTTaskType::SWITCH_TENSOR;
            submit_task(switch_task); 
            
            std::unique_lock<std::mutex> cv_lock(switch_cv_mutex);
            switch_cv.wait(cv_lock, [this, tensor]() { 
                return this->current_tensor != tensor; 
            });
            continue; 
        }
        
        // 2. 观测存量是否足够
        // 这里存在竞态的问题，后台map时可能会导致page足够时显示不够，向worker请求的情况
        // 误差最多在64（一次最多map64）。但是请求的page最后都会回收，不会导致内存泄露，所以这里理论上是安全的
        size_t current_tail = tensor->tail.load(std::memory_order_acquire);
        size_t pending_bytes = pending_map_pages.load(std::memory_order_acquire) * page_sz;
        size_t projected_tail = current_tail + pending_bytes;
        
        if (unlikely(projected_tail < new_head)) {
            size_t needed_bytes = new_head - projected_tail;
            int needed_pages = (needed_bytes + page_sz - 1) / page_sz;
            
            std::vector<int> batch_ids(needed_pages);
            int fetched = worker->tryGetHandles(needed_pages, batch_ids.data());
            
            // 如果本地获取不够，开始向 manager 索要并自旋等待
            if (fetched < needed_pages) {
                int remaining = needed_pages - fetched;
                worker->requestPages(remaining);
                
                int current_offset = fetched;
                const int MAX_SPIN_RETRIES = 1000000; 
                int spin_count = 0;
                
                while (remaining > 0) {
                    size_t batch_size = worker->tryGetHandles(remaining, batch_ids.data() + current_offset);
                    
                    if (batch_size > 0) {
                        remaining -= batch_size;
                        current_offset += batch_size;
                        spin_count = 0; 
                    } else {
                        spin_count++;
                        if (spin_count % 1000 == 0) {
                            std::this_thread::yield(); 
                        } else {
                            CPU_PAUSE();
                        }
                        if (spin_count >= MAX_SPIN_RETRIES) {
                            // 自旋超时失败，回收已拿到的页，返回 nullptr 交给上层抛出异常
                            if (current_offset > 0) {
                                batch_ids.resize(current_offset); 
                                worker->recycleHandleIds(batch_ids);
                            }
                            return nullptr; 
                        }
                    }
                }
            }
            
            // 走到这里说明 either 本地就够，or 通信求助成功拿到了所有的页
            GTTask map_task;
            map_task.type = GTTaskType::MAP;
            map_task.page_ids = std::move(batch_ids);
            worker_fetch.fetch_add(needed_pages);
            
            pending_map_pages.fetch_add(needed_pages, std::memory_order_release);
            submit_task(map_task);
        }
        
        // 3. 无锁等待后台映射推进屏障
        while (tensor->tail.load(std::memory_order_acquire) < new_head) {
            std::this_thread::yield();
        }
        
        // 4. 安全提取
        size_t start_page = aligned_head / page_sz;
        size_t end_page = (new_head - 1) / page_sz;
        for (size_t i = start_page; i <= end_page; ++i) {
            int page_id = tensor->mapped_page_ids[i];
            out_page_ids.push_back(page_id);
            page_ref_counts[page_id].fetch_add(1, std::memory_order_relaxed);
        }
        
        tensor->head = new_head; 
        tensor->active_allocations.fetch_add(1, std::memory_order_relaxed);

        size_t target_sealed = new_head / page_sz;
        
        if (target_sealed > tensor->sealed_page_idx) {
            std::vector<int> pages_to_recycle;
            std::vector<size_t> unmap_indices;
            
            for (size_t i = tensor->sealed_page_idx; i < target_sealed; ++i) {
                int page_id = tensor->mapped_page_ids[i];
                if (page_id != -1) {
                    // TensorMeta 主动放弃保底引用 (1)！
                    // 如果这个页上的 PyTorch 张量恰好都已经被 free 了，这里就会归零并触发回收！
                    if (page_ref_counts[page_id].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        pages_to_recycle.push_back(page_id);
                        unmap_indices.push_back(i);
                    }
                }
            }
            tensor->sealed_page_idx = target_sealed; // 推进封存线
            
            // 如果碰巧回收到了句柄，同样执行我们在 free 里定下的规矩：拆分 MAP 任务闭环反哺
            if (!pages_to_recycle.empty()) {
                GTTask unmap_task;
                unmap_task.type = GTTaskType::UNMAP;
                unmap_task.tensor = tensor;
                unmap_task.unmap_indices = std::move(unmap_indices);
                submit_task(unmap_task); 

                size_t recycle_count = pages_to_recycle.size();
                pending_map_pages.fetch_add(recycle_count, std::memory_order_release);
                
                for (size_t i = 0; i < recycle_count; i += MAX_MAP_BATCH) {
                    size_t chunk = std::min(MAX_MAP_BATCH, recycle_count - i);
                    GTTask map_task;
                    map_task.type = GTTaskType::MAP;
                    map_task.page_ids = std::vector<int>(pages_to_recycle.begin() + i, pages_to_recycle.begin() + i + chunk);
                    submit_task(map_task);
                }
            }
        }
        
        return (void*)(tensor->v_addr + aligned_head);
    }
}

void GlobalTensor::free(void* ptr, const std::vector<int>& page_ids) {
    size_t page_sz = worker->getPageSize();
    CUdeviceptr v_ptr = (CUdeviceptr)ptr;
    CUdeviceptr base_v_addr = v_ptr & ~(page_sz - 1);

    std::shared_ptr<TensorMeta> target_tensor = nullptr;
    {
        std::lock_guard<std::mutex> lock(gt_mutex);
        for (auto& t : tensors) {
            if (v_ptr >= t->v_addr && v_ptr < t->v_addr + t->capacity) {
                target_tensor = t; break;
            }
        }
    }
    if (unlikely(!target_tensor)) return;

    size_t start_idx = (base_v_addr - target_tensor->v_addr) / page_sz;
    std::vector<int> pages_to_recycle;
    std::vector<size_t> unmap_indices;

    for (size_t i = 0; i < page_ids.size(); ++i) {
        int page_id = page_ids[i];
        if (page_ref_counts[page_id].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            pages_to_recycle.push_back(page_id);
            unmap_indices.push_back(start_idx + i);
        }
    }

    if (!pages_to_recycle.empty()) {
        //  生成中优先级 MAP 任务，补贴给全局存量池
        size_t total_pages = pages_to_recycle.size();
        
        // 全局余量一次性加够，减少原子操作开销
        pending_map_pages.fetch_add(total_pages, std::memory_order_release);
        
        for (size_t i = 0; i < total_pages; i += MAX_MAP_BATCH) {
            size_t chunk_size = std::min(MAX_MAP_BATCH, total_pages - i);
            
            GTTask map_task;
            map_task.type = GTTaskType::MAP;
            // 迭代器切片构造 Vector
            map_task.page_ids = std::vector<int>(
                pages_to_recycle.begin() + i, 
                pages_to_recycle.begin() + i + chunk_size
            );
            
            submit_task(map_task);
        }

        // 生成最低优先级 UNMAP 任务，解绑旧地址
        // 后台已经是严格的 pop_back 单步执行，这里不需要切分，直接整体提交
        GTTask unmap_task;
        unmap_task.type = GTTaskType::UNMAP;
        unmap_task.tensor = target_tensor;
        unmap_task.unmap_indices = std::move(unmap_indices);
        submit_task(unmap_task); 
    }

    target_tensor->active_allocations.fetch_sub(1, std::memory_order_acq_rel);
}

void GlobalTensor::gt_worker_loop() {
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