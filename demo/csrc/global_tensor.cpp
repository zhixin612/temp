#include "include/global_tensor.h"
#include <stdexcept>
#include <algorithm>

GlobalTensor::GlobalTensor(
        Worker* w,
        const std::vector<CUmemGenericAllocationHandle>& handles, 
        int dev, 
        size_t v_size
    ): worker(w),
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

size_t GlobalTensor::get_required_pages(size_t size) {
    if (size == 0) return 0;

    constexpr size_t alignment = 512;
    size_t page_sz = worker->getPageSize();

    while (true) {
        std::unique_lock<std::mutex> alock(alloc_mutex);
        auto tensor = current_tensor;

        size_t current_head = tensor->head.load(std::memory_order_relaxed);
        size_t aligned_head = (current_head + alignment - 1) & ~(alignment - 1);
        size_t new_head = aligned_head + size;

        if (unlikely(new_head > tensor->capacity)) {
            GTTask switch_task;
            switch_task.type = GTTaskType::SWITCH_TENSOR;
            submit_task(switch_task);

            alock.unlock();
            std::unique_lock<std::mutex> cv_lock(switch_cv_mutex);
            switch_cv.wait(cv_lock, [this, tensor]() {
                return this->current_tensor != tensor;
            });
            continue;
        }

        size_t current_tail;
        size_t pending_bytes;
        uint32_t seq;
        do {
            seq = worker_map_seqlock.load(std::memory_order_acquire);
            if (seq & 1) {
                std::this_thread::yield();
                continue;
            }
            current_tail = tensor->tail.load(std::memory_order_acquire);
            pending_bytes = pending_map_pages.load(std::memory_order_acquire) * page_sz;
        } while (seq != worker_map_seqlock.load(std::memory_order_acquire));

        size_t projected_tail = current_tail + pending_bytes;
        if (projected_tail >= new_head) {
            return 0;
        }

        size_t deficit_bytes = new_head - projected_tail;
        return (deficit_bytes + page_sz - 1) / page_sz;
    }
}

size_t GlobalTensor::get_available_memory() {
    constexpr size_t alignment = 512;
    size_t page_sz = worker->getPageSize();

    while (true) {
        std::unique_lock<std::mutex> alock(alloc_mutex);
        auto tensor = current_tensor;

        size_t current_head = tensor->head.load(std::memory_order_relaxed);
        size_t aligned_head = (current_head + alignment - 1) & ~(alignment - 1);

        size_t current_tail;
        size_t pending_bytes;
        uint32_t seq;
        do {
            seq = worker_map_seqlock.load(std::memory_order_acquire);
            if (seq & 1) {
                std::this_thread::yield();
                continue;
            }
            current_tail = tensor->tail.load(std::memory_order_acquire);
            pending_bytes = pending_map_pages.load(std::memory_order_acquire) * page_sz;
        } while (seq != worker_map_seqlock.load(std::memory_order_acquire));

        size_t projected_tail = current_tail + pending_bytes;
        if (projected_tail <= aligned_head) {
            return 0;
        }

        return projected_tail - aligned_head;
    }
}

void* GlobalTensor::malloc(
        size_t size, 
        cudaStream_t stream, 
        std::vector<int>& out_page_ids
    ) {
    size_t alignment = 512;
    size_t page_sz = worker->getPageSize();
    
    while (true) {
        std::unique_lock<std::mutex> alock(alloc_mutex);
        auto tensor = current_tensor;

        size_t current_head = tensor->head.load(std::memory_order_relaxed);
        size_t aligned_head = (current_head + alignment - 1) & ~(alignment - 1);
        size_t new_head = aligned_head + size;
        
        // 1. 张量容量耗尽，触发并阻塞等待切换
        if (unlikely(new_head > tensor->capacity)) {
            GTTask switch_task; 
            switch_task.type = GTTaskType::SWITCH_TENSOR;
            submit_task(switch_task); 
            
            alock.unlock();
            std::unique_lock<std::mutex> cv_lock(switch_cv_mutex);
            switch_cv.wait(cv_lock, [this, tensor]() { 
                return this->current_tensor != tensor; 
            });
            continue; 
        }
        
        // 2. 观测存量是否足够
        size_t current_tail;
        size_t pending_bytes;
        uint32_t seq;
        do {
            seq = worker_map_seqlock.load(std::memory_order_acquire);
            // 奇数代表 Worker 正在进行原子写入中间态，让出 CPU 等待
            if (seq & 1) {
                std::this_thread::yield();
                continue;
            }
            current_tail = tensor->tail.load(std::memory_order_acquire);
            pending_bytes = pending_map_pages.load(std::memory_order_acquire) * page_sz;
        } while (seq != worker_map_seqlock.load(std::memory_order_acquire));
        
        size_t projected_tail = current_tail + pending_bytes;
        
        // bypass的路径应该属于控制面
        if (unlikely(projected_tail < new_head)) {
            return nullptr;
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
        
        tensor->head.store(new_head, std::memory_order_release);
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

size_t GlobalTensor::reclaim_to_worker(size_t target_count) {
    if (target_count == 0) return 0;
    
    size_t page_sz = worker->getPageSize();
    std::vector<int> reclaimed_handles;
    reclaimed_handles.reserve(target_count);

    std::unique_lock<std::mutex> alock(alloc_mutex);
    
    // 阶段 A：从排队的 MAP 任务中“白嫖”
    size_t stolen_from_q = task_queue.steal_map_handles(target_count, reclaimed_handles);
    if (stolen_from_q > 0) {
        worker_map_seqlock.fetch_add(1, std::memory_order_release);
        pending_map_pages.fetch_sub(stolen_from_q, std::memory_order_release);
        worker_map_seqlock.fetch_add(1, std::memory_order_release);
    }

    size_t remaining = target_count - stolen_from_q;
    
    // 阶段 B：如果不够，借用 Malloc 的状态机从 Head "空转分配"
    if (remaining > 0) {
        auto tensor = current_tensor;
        size_t current_head = tensor->head.load(std::memory_order_relaxed);
        
        // 寻找下一个完全“纯净”的物理页边界
        size_t first_pristine_idx = (current_head + page_sz - 1) / page_sz;
        size_t pristine_vaddr = first_pristine_idx * page_sz;
        size_t current_tail = tensor->tail.load(std::memory_order_acquire);
        
        std::vector<size_t> unmap_indices;
        
        // 先尝试扫尾当前 head 之前的页（包含可能已被 PyTorch 释放的脏页）
        while (remaining > 0 && tensor->sealed_page_idx < first_pristine_idx) {
            size_t i = tensor->sealed_page_idx;
            int page_id = tensor->mapped_page_ids[i];
            if (page_id != -1) {
                if (page_ref_counts[page_id].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    reclaimed_handles.push_back(page_id);
                    unmap_indices.push_back(i);
                    remaining--;
                }
            }
            tensor->sealed_page_idx++;
        }
        
        // 如果扫完历史脏页后 remaining 仍大于 0，再向后推进 head 征用精准数量的纯净页
        if (remaining > 0 && current_tail > pristine_vaddr) {
            size_t available_pages = (current_tail - pristine_vaddr) / page_sz;
            size_t pages_to_take = std::min(remaining, available_pages);
            
            if (pages_to_take > 0) {
                size_t new_head = pristine_vaddr + pages_to_take * page_sz;
                tensor->head.store(new_head, std::memory_order_release);
                
                size_t target_sealed = new_head / page_sz;
                
                for (size_t i = tensor->sealed_page_idx; i < target_sealed; ++i) {
                    int page_id = tensor->mapped_page_ids[i];
                    if (page_id != -1) {
                        if (page_ref_counts[page_id].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            reclaimed_handles.push_back(page_id);
                            unmap_indices.push_back(i);
                            remaining--;
                        }
                    }
                }
                tensor->sealed_page_idx = target_sealed; 
            }
        }
        
        if (!unmap_indices.empty()) {
            GTTask unmap_task;
            unmap_task.type = GTTaskType::UNMAP;
            unmap_task.tensor = tensor;
            unmap_task.unmap_indices = std::move(unmap_indices);
            submit_task(unmap_task);
        }
    }
    
    alock.unlock();
    
    if (!reclaimed_handles.empty()) {
        worker->recycleHandleIds(reclaimed_handles);
    }
    
    return reclaimed_handles.size(); 
}

void GlobalTensor::free(
        void* ptr, 
        const std::vector<int>& page_ids
    ) {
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
    DRIVER_CHECK(cuCtxSetCurrent(primary_ctx));
    size_t page_sz = worker->getPageSize();
    // 记录当前正在map的tensor
    std::shared_ptr<TensorMeta> map_target = current_tensor;

    while (running.load(std::memory_order_acquire)) {
        GTTask task;
        if (!task_queue.pop_highest(task)) {
            std::this_thread::yield();
            continue;
        }

        // 核心调度：根据任务类型分发到对应的处理函数
        if (task.type == GTTaskType::SWITCH_TENSOR) {
            handle_switch_tensor(map_target, page_sz);
        } 
        else if (task.type == GTTaskType::MAP) {
            handle_map_task(task, map_target, page_sz);
        } 
        else if (task.type == GTTaskType::UNMAP) {
            handle_unmap_task(task, page_sz);
        } 
        else if (task.type == GTTaskType::ADDRESS_FREE) {
            handle_address_free_task(task);
        }
    }
}

void GlobalTensor::handle_switch_tensor(
        std::shared_ptr<TensorMeta>& map_target, 
        size_t page_sz
    ) {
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
}

void GlobalTensor::handle_map_task(
        GTTask& task,
        std::shared_ptr<TensorMeta>& map_target,
        size_t page_sz
    ) {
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
        return; // 直接返回，等待下一轮处理
    }

    size_t pages_to_map = std::min(num_pages, allowed_pages);
    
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

    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    LOOP_SAFE_CALL(cuMemSetAccess(t->v_addr + current_tail, pages_to_map * page_sz, &accessDesc, 1));
    
    
    worker_map_seqlock.fetch_add(1, std::memory_order_release); // 进入奇数
    
    t->tail.fetch_add(pages_to_map * page_sz, std::memory_order_release);
    pending_map_pages.fetch_sub(pages_to_map, std::memory_order_release);
    
    worker_map_seqlock.fetch_add(1, std::memory_order_release); // 恢复偶数
    
    if (pages_to_map < num_pages) {
        GTTask remainder;
        remainder.type = GTTaskType::MAP;
        remainder.page_ids = std::vector<int>(task.page_ids.begin() + pages_to_map, task.page_ids.end());
        task_queue.requeue_map(remainder);
    }
}

void GlobalTensor::handle_unmap_task(
        GTTask& task, 
        size_t page_sz
    ) {
    auto t = task.tensor;
    
    // 【核心】只从尾部弹出一个 index 去解绑
    size_t idx = task.unmap_indices.back();
    task.unmap_indices.pop_back();
    
    cuMemUnmap(t->v_addr + idx * page_sz, page_sz);
    
    // 如果这个任务里还有没解绑完的 index，塞回队列
    if (!task.unmap_indices.empty()) {
        task_queue.requeue_unmap(task);
    }
    
    // 全局进度 +1
    size_t current_unmapped = t->unmapped_pages_count.fetch_add(1, std::memory_order_release) + 1;
    
    // 检查是否触发 ADDRESS_FREE
    if (!t->is_active && current_unmapped == t->target_unmap_count) {
        GTTask free_task; 
        free_task.type = GTTaskType::ADDRESS_FREE; 
        free_task.tensor = t;
        submit_task(free_task);
    }
}

void GlobalTensor::handle_address_free_task(GTTask& task) {
    auto t = task.tensor;
    cuMemAddressFree(t->v_addr, t->capacity);
    
    std::lock_guard<std::mutex> lock(gt_mutex);
    tensors.erase(std::remove(tensors.begin(), tensors.end(), t), tensors.end());
}
