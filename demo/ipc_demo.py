import torch
import time

def test_cold_allocation():
    # 1. 预热CUDA上下文（强制驱动初始化，防止把初始化几十毫秒的开销算进去）
    torch.empty(1, device='cuda')
    torch.cuda.synchronize()
    
    # 2. 强行清空PyTorch显存池，确保下一步分配无缓存可用，必须走底层物理分配
    torch.cuda.empty_cache()

    # 512MB 的 float32 张量元素个数
    num_elements = 512 * 1024 * 1024 // 4

    # 3. 严格的带同步测时
    t0 = time.perf_counter()
    tensor = torch.empty(num_elements, dtype=torch.float32, device='cuda')
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    elapsed_us = (t1 - t0) * 1_000_000
    print(f"PyTorch 强制底层物理分配 512MB 耗时: {elapsed_us:.2f} 微秒")

if __name__ == "__main__":
    test_cold_allocation()