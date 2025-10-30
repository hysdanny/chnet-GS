import re
import matplotlib.pyplot as plt

# 读取日志文件
log_file = "training_2025-04-04_16-18-29.log"

# 正则表达式匹配 stage_1 数值
pattern = r"stage_1:\s([\d\.]+)"

stage_1_values = []

with open(log_file, "r") as f:
    for line in f:
        match = re.search(pattern, line)
        if match:
            stage_1_values.append(float(match.group(1)))

# 绘制曲线
plt.figure(figsize=(10, 5))
plt.plot(stage_1_values, label="stage_1", color="b")
plt.xlabel("Iterations")
plt.ylabel("stage_1 Loss")
plt.title("stage_1 Loss Curve")
plt.legend()
plt.grid()

# 保存图片
plt.savefig("stage_1_curve.png", dpi=300)
plt.show()
