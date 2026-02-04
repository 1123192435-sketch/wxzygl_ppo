import matplotlib.pyplot as plt
import numpy as np

# 数据
mean_mr = [
    [0.6086, 0.0541, 0.0731, 0.0093],  # 小波动
    [0.6046, 0.055, 0.1247, 0.0103],   # 中等波动
    [0.6039, 0.0547, 0.1709, 0.0116]   # 大波动
]

labels = ['PSO', 'GA', 'DRL', 'Self-Learning Model']
groups = ['small fluctuation request', 'moderate fluctuation request', 'large fluctuation request']

# 设置位置
x = np.arange(len(groups))
bar_width = 0.2

# 优雅配色（可按需替换）
colors = ['#4D4D4D', '#5DA5DA', '#60BD68', '#B276B2']

# 绘图
fig, ax = plt.subplots(figsize=(8, 6))

for i in range(len(labels)):
    values = [group[i] for group in mean_mr]
    ax.bar(x + i * bar_width, values, width=bar_width,
           label=labels[i], color=colors[i], edgecolor='black', linewidth=0.6)

# 设置标签和格式
ax.set_xlabel('Traffic Variance Category', fontsize=12)
ax.set_ylabel('Average MR', fontsize=12)
ax.set_xticks(x + 1.5 * bar_width)
ax.set_xticklabels(groups, fontsize=11)
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()