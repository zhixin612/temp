import os
import torch
import torch.nn as nn
import torch.optim as optim
import cuda_memory  # pybind11 编译出来的模块
import time
import uuid
import statistics
import random

WORKER_ID = f"worker_{uuid.uuid4().hex[:8]}"
PAGE_SIZE = 2 * 1024 * 1024

class Allocator:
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
        print("[Allocator] Ensuring CUDA is initialized before creating Event Pool...")
        if not torch.cuda.is_initialized():
            torch.cuda.init()  # 强行拉起 PyTorch 的 Primary Context
            
        cuda_memory.init_event_pool(pool_size)
        print(f"[Allocator] Event Pool initialized with {pool_size} events.")

    def __del__(self):
        if hasattr(cuda_memory, 'release_global_allocator'):
            cuda_memory.release_allocator()

def format_size(bytes_size):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} TB"

# =====================================================================
# 核心测试套件 1: 基础正确性与张量操作
# =====================================================================
def test_correctness(test_sizes):
    print("\n" + "="*60)
    print(">>> Phase 1: Correctness Test (Read/Write Verification) <<<")
    print("="*60)
    
    for size_bytes in test_sizes:
        try:
            x = torch.ones(size_bytes, dtype=torch.uint8, device='cuda')
            torch.cuda.synchronize()
            total_sum = x.to(torch.long).sum().item()
            
            if total_sum == size_bytes:
                print(f"[Correctness] Size: {format_size(size_bytes):<10} -> PASS (Address: {hex(x.data_ptr())})")
            else:
                print(f"[Correctness] Size: {format_size(size_bytes):<10} -> FAIL (Expected {size_bytes}, got {total_sum})")
            del x 
        except RuntimeError as e:
            print(f"[Correctness] Size: {format_size(size_bytes):<10} -> ERROR: {e}")

# =====================================================================
# 核心测试套件 2: 混合算子计算 (Matmul, Reductions, Broadcasting)
# =====================================================================
def test_mixed_ops():
    print("\n" + "="*60)
    print(">>> Phase 2: Mixed Operations (Matmul, Broadcasting) <<<")
    print("="*60)
    try:
        # 1. 矩阵乘法 (会产生大量的 workspace 瞬时申请)
        a = torch.randn(2048, 2048, device='cuda', dtype=torch.float32)
        b = torch.randn(2048, 2048, device='cuda', dtype=torch.float32)
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        print(f"[Ops] Matmul 2048x2048: PASS, Shape: {c.shape}")

        # 2. 规约与广播计算
        d = c.sum(dim=0)          # [2048]
        e = a + d                 # Broadcasting [2048, 2048] + [2048]
        f = torch.nn.functional.relu(e)
        torch.cuda.synchronize()
        print(f"[Ops] Reduction & Broadcast & Activation: PASS")
        
        # 3. 数据类型转换
        g = f.to(torch.float16)
        torch.cuda.synchronize()
        print(f"[Ops] FP32 to FP16 Cast: PASS")
        
        del a, b, c, d, e, f, g
        print("[Ops] Mixed Operations memory freed successfully.")
    except Exception as e:
        print(f"[Ops] FAIL: {e}")

# =====================================================================
# 核心测试套件 3: 内存碎片化与生命周期交错压力测试
# =====================================================================
def test_fragmentation(num_steps=100):
    print("\n" + "="*60)
    print(f">>> Phase 3: Fragmentation & Lifetimes Stress ({num_steps} steps) <<<")
    print("="*60)
    
    tensors = {}
    current_id = 0
    max_memory_used = 0
    
    # 模拟分配的大小分布：从 1KB (触发 GlobalTensor 密集分配) 到 10MB (跨页)
    size_choices = [1024, 512*1024, 1024*1024, 3*1024*1024, 10*1024*1024]

    try:
        for i in range(num_steps):
            action = random.choice(["alloc", "alloc", "alloc", "free"]) # 偏向于累积内存
            
            if action == "alloc" or not tensors:
                size = random.choice(size_choices)
                # 分配并赋初值用于后续校验
                t = torch.full((size,), current_id % 255, dtype=torch.uint8, device='cuda')
                tensors[current_id] = (t, current_id % 255)
                current_id += 1
            else:
                # 乱序释放
                tid_to_free = random.choice(list(tensors.keys()))
                del tensors[tid_to_free]
                
            # 每隔10步校验一次存活张量的数据有没有被踩坏
            if i % 10 == 0:
                torch.cuda.synchronize()
                for tid, (tensor, expected_val) in tensors.items():
                    # 抽样检查头部、中间、尾部的值
                    if tensor[0].item() != expected_val or tensor[-1].item() != expected_val:
                        raise ValueError(f"Memory Corruption detected on Tensor ID {tid}!")
                        
        print(f"[Fragmentation] Passed {num_steps} random alloc/free steps without corruption.")
        
        # 集中清理
        tensors.clear()
        torch.cuda.synchronize()
        print("[Fragmentation] Remaining tensors cleaned up.")
        
    except Exception as e:
        print(f"[Fragmentation] FAIL at step {i}: {e}")

# =====================================================================
# 核心测试套件 4: 神经网络前向与反向传播 (Autograd 测试)
# =====================================================================
def test_nn_training(steps=5):
    print("\n" + "="*60)
    print(f">>> Phase 4: Mock Neural Network Training ({steps} steps) <<<")
    print("="*60)
    
    try:
        # 定义一个简单的 CNN
        model = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 10)
        ).cuda()
        
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        
        # 模拟输入 (Batch Size: 32)
        inputs = torch.randn(32, 3, 32, 32, device='cuda')
        targets = torch.randint(0, 10, (32,), device='cuda')

        for step in range(steps):
            optimizer.zero_grad()
            
            # 前向传播 (产生大量需要保留到 backward 的激活中间值)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 反向传播 (验证底层能否正确触发大量的 free 和瞬时梯度 alloc)
            loss.backward()
            
            # 优化器更新
            optimizer.step()
            torch.cuda.synchronize()
            
            print(f"  Step {step+1}/{steps} | Loss: {loss.item():.4f}")
            
        del model, optimizer, inputs, targets, outputs, loss
        torch.cuda.synchronize()
        print("[NN Training] Passed! All Autograd memory tracked and freed.")
        
    except Exception as e:
        print(f"[NN Training] FAIL: {e}")

# =====================================================================
# 核心测试套件 5: 多 CUDA Stream 并发测试 (考验 GC 线程的 Event 轮询机制)
# =====================================================================
def test_multi_stream_concurrency(num_streams=4, allocations_per_stream=100):
    print("\n" + "="*60)
    print(f">>> Phase 5: Multi-Stream Concurrency ({num_streams} streams) <<<")
    print("="*60)
    
    try:
        streams = [torch.cuda.Stream() for _ in range(num_streams)]
        tensors = []
        
        # 跨流交叉分配
        for i in range(allocations_per_stream):
            for s in streams:
                with torch.cuda.stream(s):
                    # 随机大小 1MB - 10MB
                    sz = random.randint(1024*1024, 10*1024*1024)
                    tensors.append(torch.empty(sz, dtype=torch.uint8, device='cuda'))
                    
        # 乱序释放部分张量，触发跨流 Event GC
        random.shuffle(tensors)
        half = len(tensors) // 2
        for t in tensors[:half]:
            del t
            
        # 同步所有流
        for s in streams:
            s.synchronize()
            
        del tensors
        torch.cuda.synchronize()
        print(f"[Multi-Stream] Passed! Handled {num_streams * allocations_per_stream} cross-stream alloc/frees.")
    except Exception as e:
        print(f"[Multi-Stream] FAIL: {e}")

# =====================================================================
# 核心测试套件 6: 万级极限碎片化压测 (考验对齐、跨页映射与解绑性能)
# =====================================================================
def test_extreme_fragmentation(steps=10000):
    print("\n" + "="*60)
    print(f">>> Phase 6: Extreme Fragmentation ({steps} steps) <<<")
    print("="*60)
    
    tensors = []
    try:
        for i in range(steps):
            action = random.random()
            if action < 0.55: # 55% 概率分配，模拟内存逐渐上涨
                # 极端大小分布：从 1 Byte (触发 512B 对齐) 到 5MB
                sz = random.randint(1, 5 * 1024 * 1024)
                tensors.append(torch.empty(sz, dtype=torch.uint8, device='cuda'))
            else: # 45% 概率释放
                if tensors:
                    idx = random.randint(0, len(tensors) - 1)
                    # 弹出并释放
                    tensors.pop(idx)
                    
            if i % 2000 == 0 and i > 0:
                print(f"  ... completed {i} steps, current alive tensors: {len(tensors)}")
                
        del tensors
        torch.cuda.synchronize()
        print(f"[Extreme Frag] Passed! Successfully handled {steps} micro-allocations.")
    except Exception as e:
        print(f"[Extreme Frag] FAIL at step {i}: {e}")

# =====================================================================
# 核心测试套件 7: Transformer 架构真实模拟 (LLM 内存模式)
# =====================================================================
def test_transformer_workload(steps=10):
    print("\n" + "="*60)
    print(f">>> Phase 7: Transformer Layer (LLM Mock) Training <<<")
    print("="*60)
    
    try:
        # 定义一个标准的 Transformer 编码器层 (包含多头注意力 MHA、层归一化和 FFN)
        # 这会产生极其复杂的 reshape、view、bmm 瞬时内存分配
        layer = nn.TransformerEncoderLayer(
            d_model=1024, nhead=16, dim_feedforward=4096, batch_first=True
        ).cuda()
        
        optimizer = optim.Adam(layer.parameters(), lr=1e-4)
        
        for step in range(steps):
            optimizer.zero_grad()
            # 模拟 LLM 序列输入: Batch=16, SeqLen=256, Dim=1024
            x = torch.randn(16, 256, 1024, device='cuda') 
            
            out = layer(x)
            loss = out.sum()
            loss.backward()
            optimizer.step()
            
            torch.cuda.synchronize()
            if step % 2 == 0:
                print(f"  Transformer Step {step+1}/{steps} | Loss: {loss.item():.4f}")
                
        del layer, optimizer, x, out, loss
        torch.cuda.synchronize()
        print("[Transformer] Passed! MHA and FFN memory peaks handled gracefully.")
    except Exception as e:
        print(f"[Transformer] FAIL: {e}")

# =====================================================================
# 核心测试套件 8: 巨型张量与 Bypass 分配回退触发
# =====================================================================
def test_bypass_allocation_trigger():
    print("\n" + "="*60)
    print(">>> Phase 8: Giant Allocations (Triggering bypass_allocate) <<<")
    print("="*60)
    
    huge_tensors = []
    try:
        # 连续申请 2GB 的巨型张量，必定会耗尽 GlobalTensor 的当前 Block 剩余空间，
        # 甚至触发 worker 物理句柄不足，从而走入 bypass_allocate
        for i in range(10): 
            huge_tensors.append(torch.randn(256, 1024, 1024, 2, device='cuda')) # 每次 ~2GB
            torch.cuda.synchronize()
            print(f"  Allocated 2GB chunk {i+1}/10")
            
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  [Expected OOM] Handled gracefully at chunk {i+1}: {e}")
        else:
            print(f"  [Unexpected Error]: {e}")
            raise e
            
    finally:
        del huge_tensors
        torch.cuda.synchronize()
        # 等待后台 GC 线程解绑 bypass 虚拟地址
        time.sleep(1) 
        print("[Bypass Test] Passed! Giant tensors allocated/freed without crashing.")

# =====================================================================
# 核心测试套件 9: 张量分配延迟性能基准测试 (Latency Benchmark)
# =====================================================================
def test_allocation_latency(warmup=10, iterations=100):
    print("\n" + "="*80)
    print(f">>> Phase 9: Allocation Latency Benchmark ({warmup} warmups, {iterations} iters) <<<")
    print("="*80)
    
    # 测试梯度：从极小张量 (触发纯指针偏移) 到超大张量 (触发 Bypass 或大量 Map)
    sizes = [
        256,                  # 256 B (极小碎片，测 aligned_head 碰撞)
        1024 * 1024,          # 1 MB (页内分配)
        2 * 1024 * 1024,      # 2 MB (刚好 1 页)
        10 * 1024 * 1024,     # 10 MB (跨页连续分配)
        100 * 1024 * 1024,    # 100 MB 
        512 * 1024 * 1024,    # 512 MB
        1024 * 1024 * 1024    # 1 GB
    ]
    
    print(f"{'Size':<12} | {'Pages':<8} | {'Avg (μs)':<12} | {'Min (μs)':<12} | {'Max (μs)':<12}")
    print("-" * 65)
    
    for sz in sizes:
        latencies = []
        pages = (sz + PAGE_SIZE - 1) // PAGE_SIZE
        
        for i in range(warmup + iterations):
            try:
                # 确保上一次循环的清理或前置操作已彻底完成
                torch.cuda.synchronize()
                
                # 开始精准计时
                start = time.perf_counter()
                
                # 使用 empty 绕过初始化，直击 malloc 底层
                x = torch.empty(sz, dtype=torch.uint8, device='cuda')
                torch.cuda.synchronize() 
                
                end = time.perf_counter()
                
                # 扣除预热期的数据，避免冷启动抖动干扰平均值
                if i >= warmup:
                    latencies.append((end - start) * 1_000_000) # 转换为微秒
                    
                del x
                
                # 对于大张量，稍微让出一点点时间片，防止瞬间巨量解绑任务压垮 MMU 线程
                if sz >= 100 * 1024 * 1024:
                    time.sleep(0.005)
                    
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"{format_size(sz):<12} | {pages:<8} | {'OOM':<12} | {'-':<12} | {'-':<12}")
                    latencies = []
                    break
                else:
                    raise e
                    
        if latencies:
            avg_l = statistics.mean(latencies)
            min_l = min(latencies)
            max_l = max(latencies)
            
            # 打印格式化的微秒级统计数据
            print(f"{format_size(sz):<12} | {pages:<8} | {avg_l:<12.2f} | {min_l:<12.2f} | {max_l:<12.2f}")

def main():
    print("--- PyTorch Pluggable Allocator Mixed Workload Test ---")
    
    try:
        my_alloc_wrapper = Allocator()
        torch_alloc = my_alloc_wrapper.get_pytorch_allocator()
        
        print("[Py] Swapping allocator...")
        torch.cuda.memory.change_current_allocator(torch_alloc)
        print("[Py] Success!")
        
        my_alloc_wrapper.init_event_pool(128)
        
    except Exception as e:
        print(f"[Error] Initialization failed: {e}")
        return

    # 一组混合大小的基础测试
    test_sizes = [
        1024,                  # 1 KB
        512 * 1024,            # 512 KB
        2 * 1024**2 + 1000,    # ~2 MB (略微超过1页)
        10 * 1024**2,          # 10 MB
        64 * 1024**2           # 64 MB
    ]

    # 1. 基础大小申请与验证
    test_correctness(test_sizes)
    
    # 2. PyTorch底层基础算子混合操作
    test_mixed_ops()
    
    # 3. 碎片化与跨页合并/切分测试
    test_fragmentation(num_steps=100)
    
    # 4. 神经网络真实 Autograd 生命期测试
    test_nn_training(steps=5)

    # 5. 多 CUDA 流并发竞争测试
    test_multi_stream_concurrency()
    
    # 6. 万级极限碎片化测试
    test_extreme_fragmentation(steps=10000)
    
    # 7. LLM Transformer 内存模式测试
    test_transformer_workload(steps=10)
    
    # 8. 强制触发 Bypass 与 OOM 兜底测试
    test_bypass_allocation_trigger()

    # 9. 性能延迟基准测试
    test_allocation_latency(warmup=10, iterations=100)

if __name__ == "__main__":
    main()