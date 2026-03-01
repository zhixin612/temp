import torch
import cuda_memory  # pybind11 编译出来的模块
import time
import uuid
import statistics

WORKER_ID = f"worker_{uuid.uuid4().hex[:8]}"
PAGE_SIZE = 2 * 1024 * 1024

class Allocator:
    def __init__(self, worker_id=WORKER_ID, page_size=PAGE_SIZE):
        print(f"[Allocator] Initializing Global C++ Allocator for {worker_id}...")
        cuda_memory.init_allocator(worker_id, page_size)
        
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

def test_performance(test_sizes, iterations=30):
    print("\n" + "="*80)
    print(f">>> Phase 2: Latency Test ({iterations} iterations per size) <<<")
    print("="*80)
    
    print(f"{'Size':<15} | {'Pages':<8} | {'Avg (ms)':<12} | {'Min (ms)':<12} | {'Max (ms)':<12}")
    print("-" * 70)
    
    for size_bytes in test_sizes:
        latencies = []
        num_pages = (size_bytes + PAGE_SIZE - 1) // PAGE_SIZE
        
        for i in range(iterations):
            try:
                # 预先同步，保证起点纯净
                torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                
                # 触发旁路申请 (my_malloc)
                x = torch.empty(size_bytes, device='cuda', dtype=torch.uint8)
                torch.cuda.synchronize() # 确保 VMM 映射全部完成
                
                end_time = time.perf_counter()
                latencies.append((end_time - start_time) * 1000)
                
                # 触发旁路释放 (my_free -> releasePagesById)
                del x 
                torch.cuda.synchronize()
                
                # 给 Manager 一点缓冲时间回收句柄，避免请求风暴导致假性 OOM
                time.sleep(0.005) 
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"{format_size(size_bytes):<15} | {num_pages:<8} | {'OOM':<12} | {'-':<12} | {'-':<12}")
                    break # 这个大小 OOM 了，跳过剩余迭代
                else:
                    raise e
                    
        if latencies:
            avg_l = statistics.mean(latencies)
            min_l = min(latencies)
            max_l = max(latencies)
            print(f"{format_size(size_bytes):<15} | {num_pages:<8} | {avg_l:<12.3f} | {min_l:<12.3f} | {max_l:<12.3f}")

def main():
    print("--- PyTorch Pluggable Allocator Test ---")
    
    try:
        my_alloc_wrapper = Allocator()
        torch_alloc = my_alloc_wrapper.get_pytorch_allocator()
        
        print("[Py] Swapping allocator...")
        torch.cuda.memory.change_current_allocator(torch_alloc)
        print("[Py] Success!")
        
    except Exception as e:
        print(f"[Error] Initialization failed: {e}")
        return

    print("\n[Py] Initializing CUDA (Warmup)...")
    torch.cuda.init()

    # 构造广泛的测试范围 (至少 15 个大小)
    # 从 1KB 到 8GB
    test_sizes = [
        1024,                  # 1 KB (不足1页)
        512 * 1024,            # 512 KB
        1 * 1024**2,           # 1 MB
        2 * 1024**2,           # 2 MB (刚好1页)
        5 * 1024**2,           # 5 MB (跨页)
        10 * 1024**2,          # 10 MB
        32 * 1024**2,          # 32 MB
        64 * 1024**2,          # 64 MB
        128 * 1024**2,         # 128 MB
        256 * 1024**2,         # 256 MB
        512 * 1024**2,         # 512 MB
        1 * 1024**3,           # 1 GB
        2 * 1024**3,           # 2 GB
        4 * 1024**3,           # 4 GB
        6 * 1024**3,           # 6 GB
        8 * 1024**3            # 8 GB
    ]

    # 执行正确性测试
    test_correctness(test_sizes)
    
    # 执行性能测试 (测时)
    # 默认执行 30 次迭代以获取有意义的统计数据
    test_performance(test_sizes, iterations=30)

if __name__ == "__main__":
    main()