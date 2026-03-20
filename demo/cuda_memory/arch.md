# vLLM 自定义 CUDA VMM 显存池化接管方案

## 1. 核心目标与原理
通过 `torch.cuda.memory.CUDAPluggableAllocator` 将 vLLM/PyTorch 的默认显存分配器替换为基于 CUDA VMM 实现的自定义 C++ 分配器 (`cuda_memory`)。
由于接管后 PyTorch 原生的显存统计失效，必须同时**禁用 vLLM 内部的内存快照 (MemorySnapshot) 与可用显存 Profiling 机制**，防止初始化阶段触发 OOM 检查异常。

## 2. 自定义分配器接口 (`cuda_memory`)
底层提供以下 C++ 接口，并通过 Python 暴露：
* `init_allocator(worker_id, page_size, device_id)`: 初始化分配器。
* `request_memory_and_map(num_pages)`: 向终端管理申请并映射 VMM 物理句柄。
* 提供 `my_malloc` 和 `my_free` 符号供 PyTorch Pluggable Allocator 调用。

*(注：vLLM 的 `BlockPool` 类处理上层 KV Cache 逻辑，接管底层 malloc/free 后，上层行为无需更改，故省略其 API 细节)*。

## 3. vLLM 核心代码修改清单 (Diff Plan)

基于vLLM 0.11.0 V1 Engine
要成功运行 `vllm serve` 并完成推理，需对 vLLM 源码进行以下 4 处硬修改：

### 修改点 1：在 `EngineCore` 初始化前注入并替换 Allocator
**位置**: `vllm/engine/async_llm_engine.py` (或对应的 `EngineCore.__init__`)
**操作**: 拦截原生 `__init__`，先加载自定义 so 库，执行 `change_current_allocator`，并预申请显存，最后再调用原生初始化逻辑。
```python
def __init__(self, ...):
    import cuda_memory, torch, os
    device_id = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    
    # 1. 初始化 C++ Allocator
    cuda_memory.init_allocator("test", 2 * 1024 * 1024, device_id)
    
    # 2. 替换 PyTorch Allocator
    torch_alloc = torch.cuda.memory.CUDAPluggableAllocator(cuda_memory.__file__, "my_malloc", "my_free")
    torch.cuda.memory.change_current_allocator(torch_alloc)
    
    # 3. 预申请显存页
    cuda_memory.request_memory_and_map(130 * 512)
    
    # 4. 执行原版 EngineCore 初始化逻辑
    self.origin_init(...)
```

### 修改点 2：移除显存快照与 OOM 检查
**位置**: `vllm/worker/gpu_worker.py` -> `init_device()`
**操作**: 删掉或注释掉 NCCL 初始化后关于 `MemorySnapshot` 的获取与阈值判断逻辑。
```python
def init_device(self):
    # ... 保留原有的 device 设置和 NCCL init_worker_distributed_environment 逻辑 ...
    # ... 保留 set_random_seed ...

    # ================= 移除以下逻辑 =================
    # gc.collect()
    # torch.cuda.empty_cache()
    # self.init_snapshot = MemorySnapshot()
    # if self.init_snapshot.free_memory < self.requested_memory: raise ValueError(...)
    # ===============================================

    self.model_runner = GPUModelRunner(self.vllm_config, self.device)
```

### 修改点 3：写死可用 KV Cache 显存 (跳过 Profiling)
**位置**: `vllm/worker/gpu_worker.py` -> `determine_available_memory()`
**操作**: 直接返回一个固定的显存字节数（例如总显存的 80%），跳过 Dummy Forward 探测。
```python
def determine_available_memory(self) -> int:
    import torch
    # 直接写死返回固定大小，绕过原有 profiling
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory * 0.8)
    
    # ================= 移除以下逻辑 =================
    # 后续所有的 profile_run(), memory_profiling() 均不执行
    # ===============================================
```

### 修改点 4：Mock 设备内存 Profiler
**位置**: `DeviceMemoryProfiler` 类实现 (通常在 `vllm/platforms/` 或 `model_runner` 相关依赖中)
**操作**: 修改显存查询方法，强制返回 0，防止因为显存统计增量计算导致报错。
```python
class DeviceMemoryProfiler:
    def current_memory_usage(self) -> float:
        return 0  # 强制返回 0

    def __enter__(self):
        self.initial_memory = 0  # 强制初始化为 0
        return self
```

这是我写的接管pytorch池化的代码接口，其基于cuda的VMM实现。当使用pytorch申请显存的时候，会自动走我实现的malloc和free。将初始化代码修改并加入进EngineCore初始化前，能够正确接管pytorch的malloc和free。且能够成功运行vllm serve并通过发请求的方式正常推理。

发送请求并获得回复
    curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [
      {"role": "user", "content": "你好"}
    ]
  }'
{"id":"chatcmpl-c53f7628433f4e05862f7a8b025e848c","object":"chat.completion","created":1773741452,"model":"Qwen/Qwen3-0.6B","choices":用户发来一条消息“你好”。我需要先确认用户的身份和意图。这可能是一个简单的问候，也可能有其他潜在的需求。首先，我应该保持友好和热情的态度供一些积极的回应，比如询问他们的需求或提供帮助。此外，要注意保持对话的自然和流畅，避免过于机械或生硬的回应。最后，确保整个对话流程顺畅😊","refusal":null,"annotations":null,"audio":null,"function_call":null,"tool_calls":[],"reasoning_content":null},"logprobs":null,"finer":null,"system_fingerprint":null,"usage":{"prompt_tokens":9,"total_tokens":129,"completion_tokens":120,"prompt_tokens_details":null}

vLLM 内建实现的BlockPool类

**类 (Class):**
* `BlockPool`

**API 接口 (Methods):**
* `__init__(self, num_gpu_blocks: int, enable_caching: bool, enable_kv_cache_events: bool = False)`
* `get_cached_block(self, block_hash: BlockHash, kv_cache_group_ids: list[int]) -> Optional[list[KVCacheBlock]]`
* `cache_full_blocks(self, request: Request, blocks: list[KVCacheBlock], num_cached_blocks: int, num_full_blocks: int, block_size: int, kv_cache_group_id: int) -> None`
* `get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]`
* `_maybe_evict_cached_block(self, block: KVCacheBlock) -> bool` (内部方法)
* `touch(self, blocks: tuple[list[KVCacheBlock], ...]) -> None`
* `free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None`
* `reset_prefix_cache(self) -> bool`
* `get_num_free_blocks(self) -> int`
* `get_usage(self) -> float`
* `take_events(self) -> list[KVCacheEvent]`

全局Allocator实例参考
'''python
import cuda_memory
class Allocator:
    def __init__(self, worker_id=WORKER_ID, page_size=PAGE_SIZE):
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        cvd_str = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        physical_cards = cvd_str.split(",")
        device_id = int(physical_cards[local_rank])
        print(f"[Allocator] Initializing Global C++ Allocator for {worker_id} on device {device_id}...")
        
        cuda_memory.init_allocator(worker_id, page_size, device_id)

    def get_pytorch_allocator(self):
        so_path = cuda_memory.__file__
        print(f"[Allocator] Loading symbols from: {so_path}")
        try:
            return torch.cuda.memory.CUDAPluggableAllocator(
                so_path, 
                "my_malloc", 
                "my_free"
            )
        except AttributeError:
            print("[Error] Your PyTorch version is too old (<2.0). Please upgrade.")
            raise

    def request_pages(
            self,
            num: int
    ):
        return cuda_memory.request_memory_and_map(num)

    def __del__(self):
        if hasattr(cuda_memory, 'release_global_allocator'):
            cuda_memory.release_allocator()
'''

cuda_memory开放接口
### API 接口 (Functions)

* `init_allocator(const std::string& worker_id, size_t page_size, int device_id, size_t virtual_size) -> void` 初始化allocator
* `release_allocator() -> void` 调用allocator的析构
* `get_allocator_ids_and_handles(int count) -> std::vector<std::pair<int, uint64_t>>` 成对返回句柄id和句柄
* `request_allocator_memory_and_map(int count) -> size_t` 向终端管理申请一定数量的句柄，并添加map任务
* `release_allocator_memory(int count) -> void` 释放一定数量的句柄给终端管理


我将tensor分为（权重、中间激活）和kvcache两部分。在原本的代码中，这两部分都可以通过pytorch动态申请tensor，也就是走我的接口的形式，实现tensor分配。现在，我要将kvcache单独处理。在初始化KV Cache时，不再是走pytorch的接口，而是通过Allocator的接口，比如，通过VMM的接口，创建一段虚拟显存并返回。这段虚拟显存是没有绑定句柄的。然后彻底替换其原生的BlockPool类，通过API接口，比如申请一定数量的句柄并进行map，set access的流程，将其map到虚拟显存上，使虚拟显存真正可用。或者释放一定的Block，并释放句柄。

我使用的vLLM版本是0.11.0，你需要基于这个版本vLLM的代码进行修改。

你需要根据可用的API，或者你认为还需要添加的额外API，给我实现一个详细的修改的plan。在plan mode下，严禁写代码，你必须给我一份详尽且可实现的修改plan，这份plan要能够在你不存在任何上下文信息时，依旧能够依照这份plan去进行修改。

PLAN

# vLLM 0.11.0 KV Cache VMM 独立接管与动态映射完整修改计划

## 1. C++ 底层 VMM API 扩展与 Python `Allocator` 类封装
必须在底层的 C++ 库 (`cuda_memory`) 中实现并导出 API，同时在 Python 层封装为全局 `Allocator` 类，在 `EngineCore` 初始化前全局实例化。

* **C++ 底层扩展接口 (需用 PyBind11 导出)**:
    * `reserve_virtual_memory(size_t size) -> uint64_t`: 向系统预留一段连续的纯虚拟内存地址空间，返回起始裸指针。
    * `map_physical_handle(uint64_t v_addr_offset, uint64_t handle, size_t size)`: 将物理句柄映射到虚拟地址指定偏移处，并设置读写权限。
    * `unmap_physical_handle(uint64_t v_addr_offset, size_t size)`: 解除特定虚拟地址区间的物理映射。
    * *(复用已有)* `get_allocator_ids_and_handles(int count)` / `release_allocator_memory(int count)`: 终端句柄的申请与释放。

* **全局 Python `Allocator` 类 (在 EngineCore 顶层实例化)**:
    * `__init__`: 执行 `cuda_memory.init_allocator`，并调用 `torch.cuda.memory.change_current_allocator` 接管 PyTorch 默认池化。
    * 提供方法透传调用上述 C++ 接口，供下游 VMMBlockPool 和 GPUModelRunner 调用。

## 2. 构造并注入纯虚拟 KV Cache 张量 (针对 V1 Engine)
* **定位位置**: `vllm/v1/worker/gpu_model_runner.py` -> `GPUModelRunner._allocate_kv_cache_tensors`。
* **拦截与替换操作**: 彻底移除原生循环中通过全零张量强行分配物理显存的逻辑。
* **纯虚拟张量注入**: 获取原生循环所需的总字节数。调用全局 `Allocator` 的预留虚拟内存接口，获取纯虚拟地址裸指针。通过 PyTorch 的无类型存储机制（如 `torch.UntypedStorage`）将裸指针包装为一维字节型张量。该张量直接返回并流入下游的 `_reshape_kv_cache_tensors` 方法，骗过上层引擎。

## 3. 实现 Chunk-Aware 动态映射缓存池 (`VMMBlockPool`)
完全重写 `BlockPool` 类，引入 2MB 的 Chunk 概念。
* **元数据设计**:
    * 将全局虚拟空间划分为多个 2MB 的 Chunk (`blocks_per_chunk = 2MB / block_size`)。
    * 维护 Chunk 状态表：记录每个 Chunk 的 `is_mapped` (布尔值) 和 `used_blocks_count` (当前占用数)。
* **重写 `get_new_blocks`**:
    * 1. **优先复用**: 遍历状态表中 `is_mapped == True` 且 `used_blocks_count < blocks_per_chunk` 的 Chunk，分配 Block 并将计数器 +1。
    * 2. **按需映射**: 若无可用复用 Chunk，寻找一个 `is_mapped == False` 的 Chunk。调用底层 API 申请 1 个 2MB 物理句柄，调用全局 `Allocator` 的映射接口，将其映射到该 Chunk 对应的虚拟地址偏移处。将 `is_mapped` 设为 `True`，分配 Block，计数器置 1。
* **重写 `free_blocks`**:
    * 根据被释放的 Block 索引，计算其归属的 Chunk，将其 `used_blocks_count` -1。
    * **严格解绑**: 当且仅当该 Chunk 的 `used_blocks_count == 0` 时，调用全局 `Allocator` 的解绑接口，调用底层释放接口归还物理句柄，并将 `is_mapped` 设为 `False`。

## 4. vLLM 核心流程的侵入式替换与屏蔽
* **替换实例**: 强制将原版 `BlockPool` 的实例化替换为自定义的 `VMMBlockPool`，并确保其能访问到全局 `Allocator` 实例。
* **禁用 Profiling**: 在 `gpu_worker.py` 中写死 `determine_available_memory`，强制返回预设的总虚拟 Cache 容量（如总显存的 80%），跳过 dummy forward 探测。
* **禁用 Snapshot 校验**: 移除 `init_device` 阶段关于 `MemorySnapshot` 的校验，防止物理占用为 0 触发 OOM 异常。
* **Mock 设备内存 Profiler**: 将 `DeviceMemoryProfiler.current_memory_usage()` 强制返回 0。