import os
import torch
import cuda_memory  # pybind11 编译出来的模块
import time
import uuid
import statistics

WORKER_ID = f"worker_{uuid.uuid4().hex[:8]}"
PAGE_SIZE = 2 * 1024 * 1024

class Allocator:
    # 增加 min_handles 参数
    def __init__(self, worker_id=WORKER_ID, page_size=PAGE_SIZE, min_handles=64):
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        cvd_str = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        physical_cards = cvd_str.split(",")
        device_id = int(physical_cards[local_rank])
        print(f"[Allocator] Initializing Global C++ Allocator for {worker_id} on device {device_id}...")
        
        cuda_memory.init_allocator(worker_id, page_size, device_id, min_handles)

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

    def init_event_pool(self, pool_size=128):
        """安全初始化 Event 池的类方法"""
        print("[Allocator] Ensuring CUDA is initialized before creating Event Pool...")
        if not torch.cuda.is_initialized():
            torch.cuda.init()  # 强行拉起 PyTorch 的 Primary Context
            
        cuda_memory.init_event_pool(pool_size)
        print(f"[Allocator] Event Pool initialized with {pool_size} events.")

    def __del__(self):
        if hasattr(cuda_memory, 'release_global_allocator'):
            cuda_memory.release_allocator()

def format_size(bytes_size):
    """辅助函数：将字节数格式化为易读的字符串"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} TB"

def test_correctness(test_sizes):
    print("\n" + "="*50)
    print(">>> Phase 1: Correctness Test (Read/Write Verification) <<<")
    print("="*50)
    
    for size_bytes in test_sizes:
        try:
            # 申请张量并全部初始化为 1
            x = torch.ones(size_bytes, dtype=torch.uint8, device='cuda')
            torch.cuda.synchronize()
            print(x.size())
            print(x)
            
            # 验证数据正确性 (由于全为 1，sum 应该等于 size_bytes)
            # 对于非常大的张量，sum 可能会溢出 uint8，所以转换为 long 计算
            total_sum = x.to(torch.long).sum().item()
            
            if total_sum == size_bytes:
                print(f"[Correctness] Size: {format_size(size_bytes):<10} -> PASS (Address: {hex(x.data_ptr())})")
            else:
                print(f"[Correctness] Size: {format_size(size_bytes):<10} -> FAIL (Expected {size_bytes}, got {total_sum})")
                
            del x # 触发 my_free
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "not enough memory" in str(e).lower():
                print(f"[Correctness] Size: {format_size(size_bytes):<10} -> SKIP (OOM)")
            else:
                print(f"[Correctness] Size: {format_size(size_bytes):<10} -> ERROR: {e}")

def test_performance(test_sizes, warmup_iterations=5, iterations=30):
    print("\n" + "="*80)
    print(f">>> Phase 2: Latency Test ({warmup_iterations} warmups, {iterations} testing per size) <<<")
    print("="*80)
    
    print(f"{'Size':<15} | {'Pages':<8} | {'Avg (μs)':<12} | {'Min (μs)':<12} | {'Max (μs)':<12}")
    print("-" * 70)
    
    for size_bytes in test_sizes:
        latencies = []
        num_pages = (size_bytes + PAGE_SIZE - 1) // PAGE_SIZE
        
        # 总循环次数 = 预热次数 + 实际测试次数
        total_iterations = warmup_iterations + iterations
        
        for i in range(total_iterations):
            try:
                # 预先同步，保证起点纯净
                torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                
                # 触发旁路申请 (my_malloc)
                x = torch.empty(size_bytes, device='cuda', dtype=torch.uint8)
                torch.cuda.synchronize() # 确保 VMM 映射全部完成
                
                end_time = time.perf_counter()
                
                # 关键修改：只有跳过 pre-warmup 阶段后，才将数据计入延迟列表
                if i >= warmup_iterations:
                    latencies.append((end_time - start_time) * 1000 * 1000)
                
                # 触发旁路释放 (my_free -> releasePagesById)
                del x 
                torch.cuda.synchronize()
                
                # 给 Manager 一点缓冲时间回收句柄，避免请求风暴导致假性 OOM
                time.sleep(0.05) 
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    # 区分是预热阶段 OOM 还是测试阶段 OOM
                    stage = "OOM (Warmup)" if i < warmup_iterations else "OOM"
                    print(f"{format_size(size_bytes):<15} | {num_pages:<8} | {stage:<12} | {'-':<12} | {'-':<12}")
                    latencies = [] # 清空 latencies，避免后续触发正常打印逻辑
                    break # 这个大小 OOM 了，跳过剩余迭代
                else:
                    raise e
                    
        # 只有在成功收集到测试数据（没有 OOM）的情况下才计算并打印
        if latencies:
            avg_l = statistics.mean(latencies)
            min_l = min(latencies)
            max_l = max(latencies)
            print(f"{format_size(size_bytes):<15} | {num_pages:<8} | {avg_l:<12.3f} | {min_l:<12.3f} | {max_l:<12.3f}")

def test_performance_detailed(test_sizes, warmup_iterations=5, iterations=30):
    """
    详细测试版本：保留预热机制，输出每一次的详细测量结果，而非聚合指标。
    """
    print("\n" + "="*100)
    print(f">>> Phase 2: Detailed Latency Test ({warmup_iterations} warmups, {iterations} testing per size) <<<")
    print("="*100)
    
    # 修改表头，为详细数据留出空间
    print(f"{'Size':<15} | {'Pages':<8} | {'All Latencies (ms)'}")
    print("-" * 100)
    
    for size_bytes in test_sizes:
        latencies = []
        num_pages = (size_bytes + PAGE_SIZE - 1) // PAGE_SIZE
        
        # 总循环次数 = 预热次数 + 实际测试次数
        total_iterations = warmup_iterations + iterations
        
        for i in range(total_iterations):
            try:
                # 预先同步，保证起点纯净
                torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                
                # 触发旁路申请 (my_malloc)
                x = torch.empty(size_bytes, device='cuda', dtype=torch.uint8)
                torch.cuda.synchronize() # 确保 VMM 映射全部完成
                
                end_time = time.perf_counter()
                
                # 关键修改：只有跳过 pre-warmup 阶段后，才将数据计入延迟列表
                if i >= warmup_iterations:
                    latencies.append((end_time - start_time) * 1000)
                
                # 触发旁路释放 (my_free -> releasePagesById)
                del x 
                torch.cuda.synchronize()
                
                # 给 Manager 一点缓冲时间回收句柄，避免请求风暴导致假性 OOM
                time.sleep(10) 
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    # 区分是预热阶段 OOM 还是测试阶段 OOM
                    stage = "OOM (Warmup)" if i < warmup_iterations else "OOM"
                    print(f"{format_size(size_bytes):<15} | {num_pages:<8} | {stage}")
                    latencies = [] # 清空 latencies，避免后续触发正常打印逻辑
                    break # 这个大小 OOM 了，跳过剩余迭代
                else:
                    raise e
                    
        # 直接输出所有测试数据
        if latencies:
            # 将所有浮点数格式化为保留 3 位小数的字符串，并用逗号连接
            formatted_latencies = ", ".join([f"{l:.3f}" for l in latencies])
            print(f"{format_size(size_bytes):<15} | {num_pages:<8} | [{formatted_latencies}]")

def main():
    print("--- PyTorch Pluggable Allocator Test ---")
    
    try:
        my_alloc_wrapper = Allocator()
        torch_alloc = my_alloc_wrapper.get_pytorch_allocator()
        
        print("[Py] Swapping allocator...")
        torch.cuda.memory.change_current_allocator(torch_alloc)
        print("[Py] Success!")
        
        # 安全初始化 Event 池 (会自动检查并拉起 Context)
        my_alloc_wrapper.init_event_pool(128)
        
    except Exception as e:
        print(f"[Error] Initialization failed: {e}")
        return

    # 从 1KB 到 8GB
    test_sizes = [
        2 * 1024**2 + 1000,           # 2 MB (刚好1页)
        # 10 * 1024**2,          # 10 MB
        # 32 * 1024**2,          # 32 MB
        # 64 * 1024**2,          # 64 MB
        # 128 * 1024**2,         # 128 MB
        # 256 * 1024**2,         # 256 MB
        # 8 * 1024**2,         # 512 MB
        # 1 * 1024**3,           # 1 GB
        # 2 * 1024**3,           # 2 GB
        # 4 * 1024**3,           # 4 GB
        # 6 * 1024**3,           # 6 GB
        # 8 * 1024**3            # 8 GB
    ]

    # 执行正确性测试
    test_correctness(test_sizes)
    
    # 执行性能测试 (测时)
    # 默认执行 30 次迭代以获取有意义的统计数据
    # test_performance(test_sizes, iterations=30)
    # test_performance_detailed(test_sizes, warmup_iterations=5, iterations=30)

if __name__ == "__main__":
    main()