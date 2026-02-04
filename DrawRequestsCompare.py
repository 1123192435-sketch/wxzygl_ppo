
import matplotlib.pyplot as plt
import scipy.io


from Constants import *


#对比不同请求数据下，某一时刻的柱状图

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
data_matrix = mat_data['request_240']

moderate_fluctuation_data = scipy.io.loadmat('requests/request_240_1_0.3.mat')
moderate_fluctuation_data_matrix = moderate_fluctuation_data['request_240_1_0.3']

large_fluctuation_data = scipy.io.loadmat('requests/request_240_1_0.5.mat')

large_fluctuation_data_matrix = large_fluctuation_data['request_240_1_0.5']

i=0
Traffic_demand_0 = data_matrix[:, i]
Traffic_demand_1 = moderate_fluctuation_data_matrix[:, i]
Traffic_demand_2 = large_fluctuation_data_matrix[:, i]


x = np.arange(len(Traffic_demand_0))  # 横坐标索引
width = 0.3  # 柱状图宽度

plt.figure(figsize=(12, 8))
plt.bar(x - width/2, Traffic_demand_0, width, label='Small fluctuation request data', color='#A6CEE3', edgecolor='black', hatch='/')
# plt.bar(x, Traffic_demand_1, width, label='Moderate fluctuation request data', color='#1F78B4', edgecolor='black', hatch='\\')
plt.bar(x + width/2, Traffic_demand_2, width, label='Large fluctuation request data', color='#B2DF8A', edgecolor='black', hatch='-')

plt.xlabel('Beam')
plt.ylabel('Requested Traffic [Mbps]')
plt.title('The comparison of request data at the same off-peak time slot')
# plt.title('The comparison of request data at the same peak time slot')
plt.legend(loc='upper right')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.show()