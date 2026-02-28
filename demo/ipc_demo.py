import torch
import time

# 预热环境
torch.empty(1, device='cuda')

# 模拟 10 次分配并立即填入数据（这才能体现带宽）
st = time.time()
for i in range(10):
    # fill_(1) 会强制 GPU 真正去操作这块内存
    x = torch.empty(2000 * 1024 * 1024, device='cuda', dtype=torch.uint8).fill_(1)
    # 强制同步，确保这一轮分配和写入真的完了
    torch.cuda.synchronize() 

ed = time.time()

print(f"真实平均耗时: {(ed - st) * 1000 / 10:.2f} 毫秒")