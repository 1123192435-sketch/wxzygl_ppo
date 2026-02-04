import numpy as np
import matplotlib.pyplot as plt

# 读取三个 numpy 保存的 txt 文件
file1 = 'images/fitness/lists/自学习模型启发式算法_原始请求.txt'
file2 = 'images/fitness/lists/自学习模型启发式算法_1_0.3请求.txt'
file3 = 'images/fitness/lists/自学习模型启发式算法_1_0.5请求.txt'

data1 = np.loadtxt(file1, delimiter=',')
data2 = np.loadtxt(file2, delimiter=',')
data3 = np.loadtxt(file3, delimiter=',')

# 绘制到一张图中
plt.figure(figsize=(8, 6))
plt.plot(data1, label='small fluctuation request', linestyle='solid')
plt.plot(data2, label='moderate fluctuation request', linestyle='dashed')
plt.plot(data3, label='large fluctuation request', linestyle='dashdot')

# 添加图例、标签和网格
plt.xlabel('Slot')
plt.ylabel('MR')
plt.legend(loc='upper right')
plt.grid(True)
plt.tight_layout()
# 显示图像
plt.show()



# # 读取两个numpy保存的txt曲线
# file1 = 'images/fitness/lists/预训练模型推理_原始请求.txt'
# file2 = 'images/fitness/lists/预训练模型启发式算法_原始请求.txt'
#
# data1 = np.loadtxt(file1, delimiter=',')
# data2 = np.loadtxt(file2, delimiter=',')
#
# # 绘制到一张图中
# plt.figure(figsize=(8, 6))
# plt.plot(data1, label='Model (step 1 of proposed method)', linestyle='solid')
# plt.plot(data2, label='Heuristic algorithm (step 2 of proposed method)', linestyle='dashdot')
#
# # 添加图例、标签和网格
# plt.xlabel('Slot')
# plt.ylabel('MR')
# plt.legend(loc='upper right')
# plt.grid(True)
# plt.tight_layout()
#
# # 显示图像
# plt.show()