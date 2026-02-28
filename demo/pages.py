import torch
import cuda_memory  # 这是 pybind11 编译出来的模块
import time
import uuid

# 修改：使用唯一的 worker_id 替代 socket_path
WORKER_ID = f"worker_{uuid.uuid4().hex[:8]}"
PAGE_SIZE = 2 * 1024 * 1024

class Allocator:
    def __init__(self, worker_id=WORKER_ID, page_size=PAGE_SIZE):
        # 1. 初始化 C++ 全局对象 (执行 ZMQ 注册握手并启动后台线程)
        print(f"[Allocator] Initializing Global C++ Allocator for {worker_id}...")
        # 注意：这里调用的方法名需要与 pybind11 绑定的名字完全一致
        cuda_memory.init_allocator(worker_id, page_size)
        
    def get_pytorch_allocator(self):
        # 2. 获取编译好的 .so 文件路径
        so_path = cuda_memory.__file__
        print(f"[Allocator] Loading symbols from: {so_path}")
        
        # 3. 创建 PyTorch 可插拔分配器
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
        # 4. 清理资源
        if hasattr(cuda_memory, 'release_allocator_py'):
            cuda_memory.release_allocator_py()

def test_main():
    print("--- Python Worker Test ---")
    
    try:
        # 1. 实例化 Python 包装器
        my_alloc_wrapper = Allocator()
        
        # 2. 获取 PyTorch 分配器
        torch_alloc = my_alloc_wrapper.get_pytorch_allocator()
        
        # 3. 切换分配器
        print("[Py] Swapping allocator...")
        torch.cuda.memory.change_current_allocator(torch_alloc)
        print("[Py] Success!")
        
    except Exception as e:
        print(f"[Error] {e}")
        return

    # 4. 验证与性能测试
    print("\n[Py] Initializing CUDA (Warmup)...")
    try:
        # 预热：强制 PyTorch 初始化 CUDA 上下文，避免将框架初始化的时间计入测试
        torch.cuda.init()
        
        # ---- 核心测试：申请 1000 个 Pages 的时间 ----
        # 1000 pages * 2MB/page = 2000 MB (约 2GB)
        target_bytes = 1000 * PAGE_SIZE 
        
        print(f"\n[Py] >>> Start Performance Test: Allocating 1000 Pages ({target_bytes / 1024**2:.0f} MB) <<<")
        
        # 使用高精度计时器
        start_time = time.perf_counter()
        
        # 创建 Tensor，这将直接触发 C++ 端的 my_malloc -> requestPages 
        x = torch.empty(target_bytes, device='cuda', dtype=torch.uint8)
        
        # 显式同步，确保真实的 CUDA 操作（即使现在是假指针）完成
        torch.cuda.synchronize()
        
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000
        
        print(f"[Py] Tensor created at memory address: {x.data_ptr()}")
        print(f"[Py] Time to allocate 1000 pages: {elapsed_ms:.3f} ms")
        
        # ---- 进阶测试：连续高频申请与释放 ----
        print("\n[Py] >>> Start Stress Test: 10 Iterations of 1000 Pages <<<")
        
        # 显式删除 x，触发 C++ 端的 my_free -> 压入 SPSC 无锁队列释放
        del x 
        torch.cuda.synchronize() # 稍微等一下释放流程
        
        start_time_loop = time.perf_counter()
        tensors = []
        for i in range(10):
            # 每次申请 100 个 pages (200MB)
            t_bytes = 1000 * PAGE_SIZE
            tensors.append(torch.empty(t_bytes, device='cuda', dtype=torch.uint8))
            
        torch.cuda.synchronize()
        end_time_loop = time.perf_counter()
        elapsed_loop_ms = (end_time_loop - start_time_loop) * 1000
        
        print(f"[Py] Time for 10 consecutive allocations: {elapsed_loop_ms:.3f} ms")

    except Exception as e:
        print(f"[Py] Runtime Error: {e}")

if __name__ == "__main__":
    test_main()