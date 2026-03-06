#include "include/global_tensor.h"
#include <stdexcept>
#include <algorithm>

GlobalTensor::GlobalTensor(Worker* w,
                           const std::vector<CUmemGenericAllocationHandle>& handles, 
                           int dev, 
                           size_t v_size)
    : worker(w), cached_handles(handles), device(dev), virtual_size(v_size) {
    create_new_tensor();
}

GlobalTensor::~GlobalTensor() {
    std::lock_guard<std::mutex> lock(gt_mutex);
    
    // 清理活跃的 tensors
    for (auto& tensor : tensors) {
        if (tensor->tail > 0) DRIVER_CHECK(cuMemUnmap(tensor->v_addr, tensor->tail));
        DRIVER_CHECK(cuMemAddressFree(tensor->v_addr, tensor->capacity));
        
        if (!tensor->mapped_page_ids.empty()) {
            std::vector<int> recycle_ids(tensor->mapped_page_ids.begin(), tensor->mapped_page_ids.end());
            worker->recycleHandleIds(recycle_ids);
        }
    }
    tensors.clear();

    // 清理尚未被 allocator 消费的 dead_tensors 
    UnmapJob job;
    while (dead_tensors_queue.try_dequeue(job)) {
        size_t page_sz = worker->getPageSize();
        // 尝试安全解绑全部 capacity，忽略 NOT_MAPPED 报错
        for (size_t i = job.current_idx; i < job.capacity / page_sz; ++i) {
            cuMemUnmap(job.v_addr + i * page_sz, page_sz);
        }
        DRIVER_CHECK(cuMemAddressFree(job.v_addr, job.capacity));
        
        if (job.current_idx < job.mapped_page_ids.size()) {
            std::vector<int> recycle_ids(job.mapped_page_ids.begin() + job.current_idx, job.mapped_page_ids.end());
            worker->recycleHandleIds(recycle_ids);
        }
    }
}

void GlobalTensor::create_new_tensor() {
    auto tensor = std::make_shared<TensorMeta>(virtual_size);
    DRIVER_CHECK(cuMemAddressReserve(&tensor->v_addr, virtual_size, 0, 0, 0));
    
    tensors.push_back(tensor);
    current_tensor = tensor;
}

// 提取死亡的块转换为 UnmapJob 扔给队列
void GlobalTensor::mark_tensor_dead(std::shared_ptr<TensorMeta> tensor) {
    UnmapJob job;
    job.v_addr = tensor->v_addr;
    job.capacity = tensor->capacity;
    // tensor 的 mapped_page_ids 要么在切换时已被掏空，要么只剩未被使用的页
    job.mapped_page_ids.assign(
        std::make_move_iterator(tensor->mapped_page_ids.begin()),
        std::make_move_iterator(tensor->mapped_page_ids.end())
    );
    job.current_idx = 0;
    job.is_bypass = false;
    dead_tensors_queue.enqueue(job);
}

bool GlobalTensor::extract_unmap_job(UnmapJob& job) {
    return dead_tensors_queue.try_dequeue(job);
}

bool GlobalTensor::has_dead_blocks_approx() const {
    return dead_tensors_queue.size_approx() > 0;
}

void GlobalTensor::map_pages_to_tail(const int* page_ids, size_t count) {
    if (count == 0) return;

    std::lock_guard<std::mutex> lock(gt_mutex);
    size_t page_sz = worker->getPageSize();
    
    // 1. 提前预判当前张量还能吃下多少页
    size_t available_bytes = current_tensor->capacity - current_tensor->tail;
    size_t available_pages = available_bytes / page_sz;
    
    // 2. 划分哪些拿来 map，哪些直接回收
    size_t pages_to_map = std::min(count, available_pages);
    size_t pages_to_recycle = count - pages_to_map;
    
    // 3. 批量 Map 能够装下的部分
    if (pages_to_map > 0) {
        size_t map_start_offset = current_tensor->tail;
        
        for (size_t i = 0; i < pages_to_map; ++i) {
            int page_id = page_ids[i];
            DRIVER_CHECK(cuMemMap(current_tensor->v_addr + current_tensor->tail, page_sz, 0, cached_handles[page_id], 0));
            current_tensor->mapped_page_ids.push_back(page_id);
            current_tensor->tail += page_sz;
        }
        
        // 一次性赋予这批新页的读写权限
        CUmemAccessDesc accessDesc = {};
        accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        accessDesc.location.id = device;
        accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        DRIVER_CHECK(cuMemSetAccess(current_tensor->v_addr + map_start_offset, pages_to_map * page_sz, &accessDesc, 1));
    }
    
    // 4. 装不下的直接无情回收，绝不在后台触发笨重的切块逻辑
    if (pages_to_recycle > 0) {
        std::vector<int> recycle_ids(page_ids + pages_to_map, page_ids + count);
        worker->recycleHandleIds(recycle_ids);
    }
}

void* GlobalTensor::malloc(size_t size, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gt_mutex);
    size_t page_sz = worker->getPageSize();
    size_t alignment = 512; 
    size_t aligned_head = (current_tensor->head + alignment - 1) & ~(alignment - 1);

    if (aligned_head + size > current_tensor->capacity) {
        current_tensor->is_active = false;
        
        size_t fully_consumed = current_tensor->head / page_sz;
        size_t touched = (aligned_head + page_sz - 1) / page_sz;
        size_t to_pop = touched - fully_consumed;
        for (size_t i = 0; i < to_pop; ++i) {
            if (!current_tensor->mapped_page_ids.empty()) {
                current_tensor->mapped_page_ids.pop_front();
            }
        }

        std::vector<int> transfer_ids(current_tensor->mapped_page_ids.begin(), current_tensor->mapped_page_ids.end());
        current_tensor->mapped_page_ids.clear();

        auto old_tensor = current_tensor;
        create_new_tensor();
        aligned_head = 0;

        for (int id : transfer_ids) {
            DRIVER_CHECK(cuMemMap(current_tensor->v_addr + current_tensor->tail, page_sz, 0, cached_handles[id], 0));
            CUmemAccessDesc accessDesc = {};
            accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDesc.location.id = device;
            accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRIVER_CHECK(cuMemSetAccess(current_tensor->v_addr + current_tensor->tail, page_sz, &accessDesc, 1));
            
            current_tensor->mapped_page_ids.push_back(id);
            current_tensor->tail += page_sz;
        }
        
        if (old_tensor->active_ptrs.empty()) {
            auto it = std::find(tensors.begin(), tensors.end(), old_tensor);
            if (it != tensors.end()) {
                mark_tensor_dead(old_tensor);
                tensors.erase(it);
            } else {
                LOGW("Failed to find old_tensor: %p in tensors list during cleanup, it should not happen", old_tensor);
            }
        }
    }

    size_t required_tail = aligned_head + size;
    
    if (current_tensor->tail < required_tail) {
        size_t needed_bytes = required_tail - current_tensor->tail;
        int needed_pages = (needed_bytes + page_sz - 1) / page_sz;
        
        std::vector<int> batch_ids(needed_pages);
        int fetched_count = worker->tryGetHandles(needed_pages, batch_ids.data());
        
        if (fetched_count < needed_pages) {
            if (fetched_count > 0) {
                batch_ids.resize(fetched_count);
                worker->recycleHandleIds(batch_ids);
            }
            return nullptr;
        }
        
        for (int i = 0; i < needed_pages; ++i) {
            int page_id = batch_ids[i];
            DRIVER_CHECK(cuMemMap(current_tensor->v_addr + current_tensor->tail, page_sz, 0, cached_handles[page_id], 0));
            
            CUmemAccessDesc accessDesc = {};
            accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDesc.location.id = device;
            accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRIVER_CHECK(cuMemSetAccess(current_tensor->v_addr + current_tensor->tail, page_sz, &accessDesc, 1));
            
            current_tensor->mapped_page_ids.push_back(page_id);
            current_tensor->tail += page_sz;
        }
    }

    void* ptr = (void*)(current_tensor->v_addr + aligned_head);
    
    // 计算分配后“完全被分配”的页数
    size_t old_consumed = current_tensor->head / page_sz;
    current_tensor->head = aligned_head + size;
    size_t new_consumed = current_tensor->head / page_sz;
    
    // 如果有句柄所在的地址已经完全被分配张量，那么从队头出队
    for (size_t i = 0; i < (new_consumed - old_consumed); ++i) {
        if (!current_tensor->mapped_page_ids.empty()) {
            current_tensor->mapped_page_ids.pop_front();
        }
    }
    
    {
        std::lock_guard<std::mutex> mtx(current_tensor->mtx);
        current_tensor->active_ptrs.insert(ptr);
    }

    return ptr;
}

void GlobalTensor::free(void* ptr) {
    std::lock_guard<std::mutex> lock(gt_mutex);
    for (auto it = tensors.begin(); it != tensors.end(); ++it) {
        auto& tensor = *it;
        bool found = false;
        {
            std::lock_guard<std::mutex> b_lock(tensor->mtx);
            if (tensor->active_ptrs.erase(ptr)) {
                found = true;
            }
        }
        if (found) {
            if (tensor->active_ptrs.empty() && !tensor->is_active) {
                mark_tensor_dead(tensor); 
                tensors.erase(it);
            }
            return;
        }
    }
}