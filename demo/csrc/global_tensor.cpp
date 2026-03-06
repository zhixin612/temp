#include "include/global_tensor.h"
#include <stdexcept>
#include <algorithm>

GlobalTensor::GlobalTensor(Worker* w,
                           const std::vector<CUmemGenericAllocationHandle>& handles, 
                           int dev, 
                           size_t v_size)
    : worker(w), cached_handles(handles), device(dev), virtual_size(v_size) {
    create_new_block();
}

GlobalTensor::~GlobalTensor() {
    std::lock_guard<std::mutex> lock(gt_mutex);
    
    // 清理活跃的 blocks
    for (auto& block : blocks) {
        if (block->tail > 0) DRIVER_CHECK(cuMemUnmap(block->v_addr, block->tail));
        DRIVER_CHECK(cuMemAddressFree(block->v_addr, block->capacity));
        
        size_t pages_to_return = block->mapped_page_ids.size() - block->transferred_pages;
        if (pages_to_return > 0) {
            std::vector<int> recycle_ids(block->mapped_page_ids.begin(), block->mapped_page_ids.begin() + pages_to_return);
            worker->recycleHandleIds(recycle_ids);
        }
    }
    blocks.clear();

    // 清理尚未被 allocator 消费的 dead_blocks 
    UnmapJob job;
    while (dead_blocks_queue.try_dequeue(job)) {
        size_t page_sz = worker->getPageSize();
        size_t remaining_pages = job.mapped_page_ids.size() - job.current_idx;
        if (remaining_pages > 0) {
            DRIVER_CHECK(cuMemUnmap(job.v_addr + job.current_idx * page_sz, remaining_pages * page_sz));
        }
        DRIVER_CHECK(cuMemAddressFree(job.v_addr, job.capacity));
        
        size_t non_transferred = job.mapped_page_ids.size() - job.transferred_pages;
        if (job.current_idx < non_transferred) {
            std::vector<int> recycle_ids(job.mapped_page_ids.begin() + job.current_idx, 
                                         job.mapped_page_ids.begin() + non_transferred);
            worker->recycleHandleIds(recycle_ids);
        }
    }
}

void GlobalTensor::create_new_block() {
    auto block = std::make_shared<TensorMeta>(virtual_size);
    DRIVER_CHECK(cuMemAddressReserve(&block->v_addr, virtual_size, 0, 0, 0));
    
    blocks.push_back(block);
    current_block = block;
}

// 提取死亡的块转换为 UnmapJob 扔给队列
void GlobalTensor::mark_block_dead(std::shared_ptr<TensorMeta> block) {
    UnmapJob job;
    job.v_addr = block->v_addr;
    job.capacity = block->capacity;
    job.mapped_page_ids = std::move(block->mapped_page_ids);
    job.transferred_pages = block->transferred_pages;
    job.current_idx = 0;
    job.is_bypass = false;
    dead_blocks_queue.enqueue(job);
}

bool GlobalTensor::extract_unmap_job(UnmapJob& job) {
    return dead_blocks_queue.try_dequeue(job);
}

bool GlobalTensor::has_dead_blocks_approx() const {
    return dead_blocks_queue.size_approx() > 0;
}

void GlobalTensor::map_page_to_tail(int page_id) {
    std::lock_guard<std::mutex> lock(gt_mutex);
    size_t page_sz = worker->getPageSize();
    
    // 如果尾部已经不够放这一页了，需要执行与 malloc 相同的 block 切换逻辑
    if (current_block->tail + page_sz > current_block->capacity) {
        current_block->is_active = false;
        size_t used_pages = (current_block->head + page_sz - 1) / page_sz;
        size_t total_mapped = current_block->mapped_page_ids.size();
        std::vector<int> transfer_ids;
        
        if (total_mapped > used_pages) {
            transfer_ids.assign(current_block->mapped_page_ids.begin() + used_pages, 
                                current_block->mapped_page_ids.end());
            current_block->transferred_pages = transfer_ids.size();
        }

        auto old_block = current_block;
        create_new_block();

        for (int id : transfer_ids) {
            DRIVER_CHECK(cuMemMap(current_block->v_addr + current_block->tail, page_sz, 0, cached_handles[id], 0));
            CUmemAccessDesc accessDesc = {};
            accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDesc.location.id = device;
            accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRIVER_CHECK(cuMemSetAccess(current_block->v_addr + current_block->tail, page_sz, &accessDesc, 1));
            
            current_block->mapped_page_ids.push_back(id);
            current_block->tail += page_sz;
        }
        
        if (old_block->active_ptrs.empty()) {
            auto it = std::find(blocks.begin(), blocks.end(), old_block);
            if (it != blocks.end()) {
                mark_block_dead(old_block);
                blocks.erase(it);
            }
        }
    }
    
    // 映射释放出来的 handle 给当前的尾部
    DRIVER_CHECK(cuMemMap(current_block->v_addr + current_block->tail, page_sz, 0, cached_handles[page_id], 0));
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DRIVER_CHECK(cuMemSetAccess(current_block->v_addr + current_block->tail, page_sz, &accessDesc, 1));
    
    current_block->mapped_page_ids.push_back(page_id);
    current_block->tail += page_sz;
}

void* GlobalTensor::malloc(size_t size, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gt_mutex);
    size_t page_sz = worker->getPageSize();
    size_t alignment = 512; 
    size_t aligned_head = (current_block->head + alignment - 1) & ~(alignment - 1);

    if (aligned_head + size > current_block->capacity) {
        current_block->is_active = false;
        size_t used_pages = (aligned_head + page_sz - 1) / page_sz;
        size_t total_mapped = current_block->mapped_page_ids.size();
        std::vector<int> transfer_ids;
        
        if (total_mapped > used_pages) {
            transfer_ids.assign(current_block->mapped_page_ids.begin() + used_pages, 
                                current_block->mapped_page_ids.end());
            current_block->transferred_pages = transfer_ids.size();
        }

        auto old_block = current_block;
        create_new_block();
        aligned_head = 0;

        for (int id : transfer_ids) {
            DRIVER_CHECK(cuMemMap(current_block->v_addr + current_block->tail, page_sz, 0, cached_handles[id], 0));
            CUmemAccessDesc accessDesc = {};
            accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDesc.location.id = device;
            accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRIVER_CHECK(cuMemSetAccess(current_block->v_addr + current_block->tail, page_sz, &accessDesc, 1));
            
            current_block->mapped_page_ids.push_back(id);
            current_block->tail += page_sz;
        }
        
        if (old_block->active_ptrs.empty()) {
            auto it = std::find(blocks.begin(), blocks.end(), old_block);
            if (it != blocks.end()) {
                mark_block_dead(old_block); // 代替原来的 free_block
                blocks.erase(it);
            }
        }
    }

    size_t required_tail = aligned_head + size;
    
    if (current_block->tail < required_tail) {
        size_t needed_bytes = required_tail - current_block->tail;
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
            DRIVER_CHECK(cuMemMap(current_block->v_addr + current_block->tail, page_sz, 0, cached_handles[page_id], 0));
            
            CUmemAccessDesc accessDesc = {};
            accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            accessDesc.location.id = device;
            accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRIVER_CHECK(cuMemSetAccess(current_block->v_addr + current_block->tail, page_sz, &accessDesc, 1));
            
            current_block->mapped_page_ids.push_back(page_id);
            current_block->tail += page_sz;
        }
    }

    void* ptr = (void*)(current_block->v_addr + aligned_head);
    current_block->head = aligned_head + size;
    
    {
        std::lock_guard<std::mutex> mtx(current_block->mtx);
        current_block->active_ptrs.insert(ptr);
    }

    return ptr;
}

void GlobalTensor::free(void* ptr) {
    std::lock_guard<std::mutex> lock(gt_mutex);
    for (auto it = blocks.begin(); it != blocks.end(); ++it) {
        auto& block = *it;
        bool found = false;
        {
            std::lock_guard<std::mutex> b_lock(block->mtx);
            if (block->active_ptrs.erase(ptr)) {
                found = true;
            }
        }
        if (found) {
            if (block->active_ptrs.empty() && !block->is_active) {
                mark_block_dead(block); // 代替原来的 free_block
                blocks.erase(it);
            }
            return;
        }
    }
}