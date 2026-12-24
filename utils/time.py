import torch
import torch.nn as nn
import time
from collections import defaultdict

# 添加简化的计时辅助类
class SimpleTimer:
    def __init__(self):
        self.times = defaultdict(float)
        self.counts = defaultdict(int)
        self.timers = {}
    
    def start(self, name):
        # 确保在GPU上执行时进行同步
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.timers[name] = time.time()
    
    def end(self, name):
        # 确保在GPU上执行时进行同步
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if name in self.timers:
            elapsed_time = (time.time() - self.timers[name]) * 1000  # 转换为毫秒
            self.times[name] += elapsed_time
            self.counts[name] += 1
            del self.timers[name]
    
    def reset(self):
        self.times = defaultdict(float)
        self.counts = defaultdict(int)
        self.timers = {}
    
    def summary(self):
        print("===== 模型主要部分耗时统计 ======")
        for name in ['encoder', 'lll_ViT', 'decoder']:
            if name in self.times:
                avg_time = self.times[name] / self.counts[name]
                print(f"{name}: 总时间 {self.times[name]:.3f}ms, 平均时间 {avg_time:.3f}ms, 调用次数 {self.counts[name]}")
        print("=============================")
         # 再打印其他所有被记录的模块
        print("\n===== 其他流程耗时统计 ======")
        for name in self.times:
            if name not in ['encoder', 'lll_ViT', 'decoder']:
                avg_time = self.times[name] / self.counts[name]
                print(f"{name}: 总时间 {self.times[name]:.3f}ms, 平均时间 {avg_time:.3f}ms, 调用次数 {self.counts[name]}")
        print("=============================")

# 全局计时器实例
model_timer = SimpleTimer()

# ... 原有代码保持不变 ...