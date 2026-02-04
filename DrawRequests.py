
import matplotlib.pyplot as plt
import scipy.io


from Constants import *

bandBase=[]
twta_band_num=1
band_limitation= 511
total_power_limitation= 2000
single_power_limitation= 100
BandCodes=np.ones(37)
bandInterval=500

#画请求总量的散点图
mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
print(data_matrix.shape)

# 计算每一行的和，画出请求总量的散点图
column_sums = np.sum(data_matrix, axis=0)
# print(column_sums)
# 绘制图形
plt.figure(figsize=(10,6))
# plt.plot(range(0, new_request.shape[1]), column_sums, label='Column Sums')
plt.xlabel('Time slots in a day')
plt.ylabel('Total Requested Traffic [Mbps]')
plt.scatter(range(0,data_matrix.shape[1]), column_sums, label='Column Sums')
plt.show()


# 画每个时刻的请求量的柱状图
# for i in range (data_matrix.shape[1]):
#     plt.figure(figsize=(10, 6))
#     plt.bar(range(1, 38), data_matrix[:, i], label='Requested Traffic')
#     plt.xlabel('Beam')
#     plt.ylabel('Requested Traffic[Mbps]')
#     plt.legend()
#     plt.show()

# 选择两个时刻，画柱状图
# time_slot_1 = 40
# time_slot_2 = 130
#
# # 检查时刻索引是否在有效范围内
# if time_slot_1 < data_matrix.shape[1] and time_slot_2 < data_matrix.shape[1]:
#     plt.figure(figsize=(10, 6))
#
#     # 绘制第一个时刻的请求量
#     plt.bar(range(1, 38), data_matrix[:, time_slot_1], width=0.4, label='non-peak time',
#             color='#c93f38', align='center', hatch='//')
#
#     # 绘制第二个时刻的请求量
#     plt.bar(np.array(range(1, 38)) + 0.4, data_matrix[:, time_slot_2], width=0.4, label='peak time',
#             color='#008fff', align='center')
#
#     plt.xlabel('Beam')
#     plt.ylabel('Requested Traffic [Mbps]')
#     plt.legend()
#     plt.show()


#三维图
# Create a meshgrid for the x and y axes
# x = np.arange(1, 38)  # 37 beams
# y = np.arange(1, 241)  # 240 slots
# x, y = np.meshgrid(x, y)
#
# # Transpose the data matrix to match the meshgrid shape
# z = data_matrix.T
#
# # Plot the 3D surface
# fig = plt.figure(figsize=(12, 8))
# ax = fig.add_subplot(111, projection='3d')
# ax.plot_surface(x, y, z, cmap='viridis')
#
# # Set axis labels
# ax.set_xlabel('Beam')
# ax.set_ylabel('Slot')
# ax.set_zlabel('Requested Traffic [Mbps]')
# #显示图的角度
# ax.view_init(elev=30, azim=-15)
# plt.show()
