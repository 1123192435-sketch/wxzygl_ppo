import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate

# 将原始的请求数据进行处理，使其更加符合模型的输入要求

# 加载MAT文件
mat_data = scipy.io.loadmat('requests/request.mat')  # 替换为您的MAT文件路径

# 获取数据矩阵
data_matrix = mat_data['request']  # 替换为您在MAT文件中的变量名

print(data_matrix)
print(data_matrix.shape)

new_request = 2*data_matrix
# new_request = np.tile(2 * data_matrix, (1, 3))  # 重复3次
# new_request = np.tile(2*data_matrix, (1, 10))#重复10次
# new_request = np.zeros((37, 4800))
# # 对每一行进行插值
# for i in range(37):
#     # 创建插值函数
#     f = interpolate.interp1d(np.arange(240), data_matrix[i])
#
#     # 在新的x轴上进行插值
#     new_request[i] = f(np.linspace(0, 239, 4800))

for i in range(37):
    for j in range(0,new_request.shape[1]):
        scale_factor = np.random.normal(1, 0.5)
        new_request[i, j] = new_request[i, j] * scale_factor
        if(new_request[i,j]<200):
            new_request[i,j]=200
        if(new_request[i,j]>1600):
            new_request[i,j]=1600


# # 对不同范围内的数据进行缩放，以模拟现实情况的请求突变
# for i in range(37):
#     for j in range(30,45):
#         scale_factor = (1/50)*j + 0.4
#         scale_factor = np.random.normal(scale_factor, 0.15)
#         new_request[i, j] = new_request[i, j] * scale_factor
#         if new_request[i, j] < 200:
#             new_request[i, j] = 200
#         if new_request[i, j] > 1600:
#             new_request[i, j] = 1600
#     for j in range(45, 60):
#         scale_factor = -(1 / 50) * j + 2.2
#         scale_factor = np.random.normal(scale_factor, 0.15)
#         new_request[i, j] = new_request[i, j] * scale_factor
#         if new_request[i, j] < 200:
#             new_request[i, j] = 200
#         if new_request[i, j] > 1600:
#             new_request[i, j] = 1600
#     for j in range(100,125):
#         scale_factor = -(1/125)*j + 9/5
#         scale_factor = np.random.normal(scale_factor, 0.15)
#         new_request[i, j] = new_request[i, j] * scale_factor
#         if new_request[i, j] < 200:
#             new_request[i, j] = 200
#         if new_request[i, j] > 1600:
#             new_request[i, j] = 1600
#     for j in range(125,150):
#         scale_factor = (1/125)*j - 1/5
#         scale_factor = np.random.normal(scale_factor, 0.15)
#         new_request[i, j] = new_request[i, j] * scale_factor
#         if new_request[i, j] < 200:
#             new_request[i, j] = 200
#         if new_request[i, j] > 1600:
#             new_request[i, j] = 1600
#     for j in range(150,175):
#         scale_factor = -(1/100)*j +2.5
#         scale_factor = np.random.normal(scale_factor, 0.15)
#         new_request[i, j] = new_request[i, j] * scale_factor
#         if new_request[i, j] < 200:
#             new_request[i, j] = 200
#         if new_request[i, j] > 1600:
#             new_request[i, j] = 1600
#     for j in range(175,200):
#         scale_factor = (1/100)*j - 1
#         scale_factor = np.random.normal(scale_factor, 0.15)
#         new_request[i, j] = new_request[i, j] * scale_factor
#         if new_request[i, j] < 200:
#             new_request[i, j] = 200
#         if new_request[i, j] > 1600:
#             new_request[i, j] = 1600


# 输出新数据的shape
print(new_request)
print(new_request.shape)

# 计算每一行的和
column_sums = np.sum(new_request, axis=0)

# 绘制图形

plt.figure(figsize=(20, 12))
# plt.plot(range(0, new_request.shape[1]), column_sums, label='Column Sums')
plt.scatter(range(0, new_request.shape[1]), column_sums, label='Column Sums')
plt.ylim(0, 45000)
plt.xlabel('Column Index')
plt.ylabel('Sum of 37 Numbers')
plt.title('Sum of 37 Numbers in Each Column')
plt.grid(True)
plt.legend()
plt.show()

scipy.io.savemat('requests/request_240_1_0.5.mat', {'request_240_1_0.5': new_request})  # 保存新的MAT文件
