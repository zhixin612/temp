import torch
import ctypes
import os

# 1. 加载编译好的 C++ 共享库
# 确保 libcustom_alloc.so 在当前目录下，或者填写绝对路径
lib_path = os.path.abspath("libcustom_alloc.so")
if not os.path.exists(lib_path):
    raise FileNotFoundError(f"无法找到 {lib_path}，请先执行 nvcc 编译命令。")

my_allocator_lib = ctypes.CDLL(lib_path)

# 2. 创建 PyTorch 可插拔分配器对象
# 这里的函数名必须与 C++ 代码中 extern "C" 下的函数名一致
try:
    new_alloc = torch.cuda.memory.CUDAPluggableAllocator(
        lib_path, 
        "managed_alloc", 
        "managed_free"
    )
except AttributeError:
    print("错误: 你的 PyTorch 版本可能太旧，不支持 CUDAPluggableAllocator。请升级到 PyTorch 2.0+。")
    exit(1)

# 3. 切换分配器
# 注意：这必须在任何 CUDA 内存分配之前调用！
try:
    torch.cuda.memory.change_current_allocator(new_alloc)
    print("✅ 成功切换到自定义显存分配器！")
except RuntimeError as e:
    print(f"❌ 切换失败: {e}")
    print("提示：必须在第一次调用 .cuda() 之前切换分配器。")
    exit(1)

# --- 测试部分 ---

def test_allocation():
    print("\n--- 开始分配测试 ---")
    
    # 分配一个张量，应该触发 managed_alloc
    print("1. 创建 Tensor A (10MB)...")
    x = torch.zeros(10 * 1024 * 1024, dtype=torch.int8, device='cuda')
    print(f"address of x: {x.data_ptr()}")
    
    print("2. 创建 Tensor B (10MB)...")
    y = torch.zeros(10 * 1024 * 1024, dtype=torch.int8, device='cuda')
    print(f"address of y: {y.data_ptr()}")
    
    # 释放张量，应该触发 managed_free (实际上进入缓存)
    print("3. 删除 Tensor A...")
    del x
    
    # 再次分配，应该复用 A 释放的内存
    print("4. 创建 Tensor C (10MB) - 应该复用内存...")
    z = torch.zeros(10 * 1024 * 1024, dtype=torch.int8, device='cuda')
    print(f"address of z: {z.data_ptr()}")
    
    # 强制同步以确保打印顺序
    torch.cuda.synchronize()
    print("--- 测试结束 ---\n")

if __name__ == "__main__":
    # 检查 CUDA 是否可用
    if not torch.cuda.is_available():
        print("CUDA 不可用，无法测试。")
    else:
        test_allocation()
        
        # # 打印当前显存占用情况（由 PyTorch 统计）
        # print(f"当前 PyTorch 显存占用: {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MB")