#include "include/global_tensor.h"
#include <stdexcept>
#include <algorithm>

GlobalTensor::GlobalTensor(Worker* w,
                           const std::vector<CUmemGenericAllocationHandle>& handles, 
                           int dev, 
                           size_t v_size)
    : worker(w), cached_handles(handles), device(dev), virtual_size(v_size) {
    
    page_ref_counts.reset(new std::atomic<int>[handles.size()]);
    for(size_t i = 0; i < handles.size(); ++i) {
        page_ref_counts[i].store(0, std::memory_order_relaxed);
    }
    
    create_new_tensor();
}

GlobalTensor::~GlobalTensor() {
    std::lock_guard<std::mutex> lock(gt_mutex);
    
    {
        std::lock_guard<std::mutex> lock(tensor_list_mutex);
        for (auto& tensor : tensors) {
            if (tensor->tail > 0) {
                CUresult res = cuMemUnmap(tensor->v_addr, tensor->tail);
                if (res == CUDA_ERROR_DEINITIALIZED) return; // 遇到关机信号直接溜，后续不用清理了
            }
            cuMemAddressFree(tensor->v_addr, tensor->capacity);
            
            if (!tensor->mapped_page_ids.empty()) {
                std::vector<int> recycle_ids(tensor->mapped_page_ids.begin(), tensor->mapped_page_ids.end());
                worker->recycleHandleIds(recycle_ids);
            }
        }
        tensors.clear();
    }

    UnmapJob job;
    while (dead_tensors_queue.try_dequeue(job)) {
        size_t page_sz = worker->getPageSize();
        for (size_t i = job.current_idx; i < job.mapped_tail / page_sz; ++i) {
            cuMemUnmap(job.v_addr + i * page_sz, page_sz);
        }
        if (job.capacity > 0) {
            DRIVER_CHECK(cuMemAddressFree(job.v_addr, job.capacity));
        }
        if (job.current_idx < job.mapped_page_ids.size()) {
            std::vector<int> recycle_ids(job.mapped_page_ids.begin() + job.current_idx, job.mapped_page_ids.end());
            worker->recycleHandleIds(recycle_ids);
        }
    }
}

void GlobalTensor::create_new_tensor() {
    auto tensor = std::make_shared<TensorMeta>(virtual_size);
    DRIVER_CHECK(cuMemAddressReserve(&tensor->v_addr, virtual_size, 0, 0, 0));
    {
        std::lock_guard<std::mutex> lock(tensor_list_mutex);
        tensors.push_back(tensor);
    }
    current_tensor = tensor;
}

void GlobalTensor::mark_tensor_dead(std::shared_ptr<TensorMeta> tensor) {
    UnmapJob v_free_job;
    v_free_job.v_addr = tensor->v_addr;
    v_free_job.capacity = tensor->capacity; 
    v_free_job.mapped_tail = 0;             
    v_free_job.current_idx = 0;
    v_free_job.is_bypass = false;
    dead_tensors_queue.enqueue(v_free_job);
}

bool GlobalTensor::extract_unmap_job(UnmapJob& job) {
    return dead_tensors_queue.try_dequeue(job);
}

bool GlobalTensor::has_dead_tensors_approx() const {
    return dead_tensors_queue.size_approx() > 0;
}

void GlobalTensor::map_pages_to_tail(const int* page_ids, size_t count) {
    if (count == 0) return;

    std::lock_guard<std::mutex> lock(gt_mutex);
    size_t page_sz = worker->getPageSize();
    
    size_t available_bytes = current_tensor->capacity - current_tensor->tail;
    size_t available_pages = available_bytes / page_sz;
    
    size_t pages_to_map = std::min(count, available_pages);
    size_t pages_to_recycle = count - pages_to_map;
    
    if (pages_to_map > 0) {
        size_t map_start_offset = current_tensor->tail;
        for (size_t i = 0; i < pages_to_map; ++i) {
            int page_id = page_ids[i];
            DRIVER_CHECK(cuMemMap(current_tensor->v_addr + current_tensor->tail, page_sz, 0, cached_handles[page_id], 0));
            current_tensor->mapped_page_ids.push_back(page_id);
            
            // 关键修复：赋予 TensorMeta 保底所有权
            page_ref_counts[page_id].store(1, std::memory_order_relaxed); 
            
            current_tensor->tail += page_sz;
        }
        
        CUmemAccessDesc accessDesc = {};
        accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        accessDesc.location.id = device;
        accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        DRIVER_CHECK(cuMemSetAccess(current_tensor->v_addr + map_start_offset, pages_to_map * page_sz, &accessDesc, 1));
    }
    
    if (pages_to_recycle > 0) {
        std::vector<int> recycle_ids(page_ids + pages_to_map, page_ids + count);
        worker->recycleHandleIds(recycle_ids);
    }
}

void* GlobalTensor::malloc(size_t size, cudaStream_t stream, std::vector<int>& out_page_ids) {
    std::lock_guard<std::mutex> lock(gt_mutex);
    size_t page_sz = worker->getPageSize();
    size_t alignment = 512; 
    size_t aligned_head = (current_tensor->head + alignment - 1) & ~(alignment - 1);

    if (aligned_head + size > current_tensor->capacity) {
        current_tensor->is_active = false;
        
        size_t fully_consumed = current_tensor->head / page_sz;
        size_t touched = (aligned_head + page_sz - 1) / page_sz;
        size_t to_pop = touched - fully_consumed;
        
        // 跨越张量时，释放那些已经写满且后续不再分配的物理页保底权限
        for (size_t i = 0; i < to_pop; ++i) {
            if (!current_tensor->mapped_page_ids.empty()) {
                int popped_id = current_tensor->mapped_page_ids.front();
                current_tensor->mapped_page_ids.pop_front();
                
                int prev_count = page_ref_counts[popped_id].fetch_sub(1, std::memory_order_acq_rel);
                if (prev_count == 1) { // 真正触底，回收！
                    UnmapJob job;
                    job.v_addr = current_tensor->v_addr + (fully_consumed + i) * page_sz;
                    job.capacity = 0; 
                    job.mapped_tail = page_sz;
                    job.mapped_page_ids = {popped_id};
                    job.current_idx = 0;
                    job.is_bypass = false;
                    dead_tensors_queue.enqueue(job);
                }
            }
        }

        std::vector<int> transfer_ids(current_tensor->mapped_page_ids.begin(), current_tensor->mapped_page_ids.end());
        current_tensor->mapped_page_ids.clear();

        if (!transfer_ids.empty()) {
            UnmapJob tail_unmap;
            tail_unmap.v_addr = current_tensor->v_addr + touched * page_sz;
            tail_unmap.capacity = 0; 
            tail_unmap.mapped_tail = transfer_ids.size() * page_sz;
            dead_tensors_queue.enqueue(tail_unmap);
        }

        auto old_tensor = current_tensor;
        create_new_tensor();
        aligned_head = 0;

        if (!transfer_ids.empty()) {
            CUdeviceptr start_addr = current_tensor->v_addr + current_tensor->tail;
            size_t total_mapped_sz = transfer_ids.size() * page_sz;

            for (int id : transfer_ids) {
                DRIVER_CHECK(cuMemMap(current_tensor->v_addr + current_tensor->tail, page_sz, 0, cached_handles[id], 0));
                current_tensor->mapped_page_ids.push_back(id);
                // 转移过来的句柄无需改变 ref_count，它们的主权依然属于新的 TensorMeta
                current_tensor->tail += page_sz;
            }

            CUmemAccessDesc accessDesc = {};
            accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDesc.location.id = device;
            accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRIVER_CHECK(cuMemSetAccess(start_addr, total_mapped_sz, &accessDesc, 1));
        }
        
        if (old_tensor->active_allocations.load(std::memory_order_acquire) == 0) {
            std::lock_guard<std::mutex> lock(tensor_list_mutex);
            auto it = std::find(tensors.begin(), tensors.end(), old_tensor);
            if (it != tensors.end()) {
                mark_tensor_dead(old_tensor);
                tensors.erase(it);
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
        
        if (needed_pages > 0) {
            CUdeviceptr start_addr = current_tensor->v_addr + current_tensor->tail;
            size_t total_mapped_sz = needed_pages * page_sz;

            for (int i = 0; i < needed_pages; ++i) {
                int page_id = batch_ids[i];
                DRIVER_CHECK(cuMemMap(current_tensor->v_addr + current_tensor->tail, page_sz, 0, cached_handles[page_id], 0));
                current_tensor->mapped_page_ids.push_back(page_id);
                
                page_ref_counts[page_id].store(1, std::memory_order_relaxed);
                
                current_tensor->tail += page_sz;
            }

            CUmemAccessDesc accessDesc = {};
            accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDesc.location.id = device;
            accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRIVER_CHECK(cuMemSetAccess(start_addr, total_mapped_sz, &accessDesc, 1));
        }
    }

    void* ptr = (void*)(current_tensor->v_addr + aligned_head);
    
    size_t old_consumed = current_tensor->head / page_sz;
    size_t start_page_idx = aligned_head / page_sz;
    size_t end_page_idx = (aligned_head + size - 1) / page_sz;

    for (size_t i = start_page_idx; i <= end_page_idx; ++i) {
        int page_id = current_tensor->mapped_page_ids[i - old_consumed];
        out_page_ids.push_back(page_id);
        page_ref_counts[page_id].fetch_add(1, std::memory_order_relaxed);
    }
    
    current_tensor->head = aligned_head + size;
    size_t new_consumed = current_tensor->head / page_sz;
    
    // 关键修复：当 head 跨出边界时，TensorMeta 主动释放保底权限
    for (size_t i = 0; i < (new_consumed - old_consumed); ++i) {
        if (!current_tensor->mapped_page_ids.empty()) {
            int popped_id = current_tensor->mapped_page_ids.front();
            current_tensor->mapped_page_ids.pop_front();
            
            int prev_count = page_ref_counts[popped_id].fetch_sub(1, std::memory_order_acq_rel);
            if (prev_count == 1) { // 真正触底，代表连 allocation 都没有了，回收！
                UnmapJob job;
                job.v_addr = current_tensor->v_addr + (old_consumed + i) * page_sz;
                job.capacity = 0; 
                job.mapped_tail = page_sz;
                job.mapped_page_ids = {popped_id}; 
                job.current_idx = 0;
                job.is_bypass = false;
                dead_tensors_queue.enqueue(job);
            }
        }
    }
    
    current_tensor->active_allocations.fetch_add(1, std::memory_order_relaxed);

    return ptr;
}

void GlobalTensor::free(void* ptr, const std::vector<int>& page_ids) {
    size_t page_sz = worker->getPageSize();
    CUdeviceptr v_ptr = (CUdeviceptr)ptr;
    CUdeviceptr base_v_addr = v_ptr & ~(page_sz - 1);

    std::shared_ptr<TensorMeta> target_tensor = nullptr;
    {
        std::lock_guard<std::mutex> lock(tensor_list_mutex);
        for (auto it = tensors.begin(); it != tensors.end(); ++it) {
            if (v_ptr >= (*it)->v_addr && v_ptr < (*it)->v_addr + (*it)->capacity) {
                target_tensor = *it;
                break;
            }
        }
    }

    if (!target_tensor) return;

    for (size_t i = 0; i < page_ids.size(); ++i) {
        int page_id = page_ids[i];
        int prev_count = page_ref_counts[page_id].fetch_sub(1, std::memory_order_acq_rel);
        
        if (prev_count == 1) { // 真正触底，回收！
            UnmapJob job;
            job.v_addr = base_v_addr + i * page_sz;
            job.capacity = 0; 
            job.mapped_tail = page_sz;
            job.mapped_page_ids = {page_id}; 
            job.current_idx = 0;
            job.is_bypass = false;
            dead_tensors_queue.enqueue(job);
        }
    }

    int active_allocs = target_tensor->active_allocations.fetch_sub(1, std::memory_order_acq_rel);
    if (active_allocs == 1 && !target_tensor->is_active) {
        std::lock_guard<std::mutex> lock(tensor_list_mutex);
        auto it = std::find(tensors.begin(), tensors.end(), target_tensor);
        if (it != tensors.end()) {
            mark_tensor_dead(target_tensor); 
            tensors.erase(it);
        }
    }
}