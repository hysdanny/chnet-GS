import re
import matplotlib.pyplot as plt

# 读取 .log 文件
log_file = "/raid/data_dujw/moyun/CHNet+GS/results/input=rgbd.criterion=l2.lr=0.001.bs=14.wd=1e-06.jitter=0.1.time=2025-03-06@11-11/training_2025-03-06_11-11-26.log"  # 替换成你的文件路径
with open(log_file, "r") as f:
    lines = f.readlines()

# 解析 log 数据
pattern = re.compile(r"Iter (\d+)/\d+\] .*?stage_1: ([\d.]+) \| stage_2: ([\d.]+) \| stage_3: ([\d.]+) \| stage_4: ([\d.]+) \| stage_5: ([\d.]+)")
iterations, stage_1, stage_2, stage_3, stage_4, stage_5 = [], [], [], [], [], []

for line in lines:
    match = pattern.search(line)
    if match:
        iterations.append(int(match.group(1)))
        stage_1.append(float(match.group(2)))
        stage_2.append(float(match.group(3)))
        stage_3.append(float(match.group(4)))
        stage_4.append(float(match.group(5)))
        stage_5.append(float(match.group(6)))

# 按 Iter 排序
sorted_indices = sorted(range(len(iterations)), key=lambda k: iterations[k])
iterations = [iterations[i] for i in sorted_indices]
stages = {
    "stage_1": [stage_1[i] for i in sorted_indices],
    "stage_2": [stage_2[i] for i in sorted_indices],
    "stage_3": [stage_3[i] for i in sorted_indices],
    "stage_4": [stage_4[i] for i in sorted_indices],
    "stage_5": [stage_5[i] for i in sorted_indices]
}

# 逐个绘制每个 stage 并保存
for stage_name, stage_values in stages.items():
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, stage_values, label=stage_name, linewidth=1, color="b")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve for {stage_name}")
    plt.legend()
    plt.grid(True)
    
    # 保存图片
    plt.savefig(f"{stage_name}.png", dpi=300)
    plt.close()
