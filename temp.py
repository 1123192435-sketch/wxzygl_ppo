from collections import deque
from filecmp import cmp
import functools
from numpy import *
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import math
import itur
import time
import util
import myutil
import openpyxl
import scipy.io

from Constants import *

bandBase=[]
twta_band_num=1
band_limitation= 511
total_power_limitation= 2000
single_power_limitation= 100
BandCodes=np.ones(37)
bandInterval=500

beamPos = myutil.beamLocation(radius, 3)
# print("beamPos:",beamPos)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
# print("distance=", distance)
# mat_data = scipy.io.loadmat('requests/request.mat')  # 替换为您的MAT文件路径
#
# # 获取数据矩阵
# data_matrix = mat_data['request']  # 替换为您在MAT文件中的变量名
#
# print(data_matrix)
# print(data_matrix.shape)
#
# # 计算每一行的和
# column_sums = 2*np.sum(data_matrix, axis=0)
# print(column_sums)
# # 绘制图形
#
# plt.figure(figsize=(20,12))
# # plt.plot(range(0, new_request.shape[1]), column_sums, label='Column Sums')
# plt.scatter(range(0,data_matrix.shape[1]), column_sums, label='Column Sums')
#
# plt.xlabel('Column Index')
# plt.ylabel('Sum of 37 Numbers')
# plt.title('Sum of 37 Numbers in Each Column')
# plt.grid(True)
# plt.legend()
# plt.show()

# df=pd.read_csv('dataset.csv')
# print(df)
# row=df.iloc[0]
# print(row)
# data=row["Band_Binary_2"]
# print(data)
# print(type(data))


# print(type())

# mat_data = scipy.io.loadmat('request.mat')  # 替换为您的MAT文件路径
# # 获取数据矩阵
# data_matrix = mat_data['request']  # 替换为您在MAT文件中的变量名
#
# df=pd.read_csv('dataset_pb.csv')
# print(df)
# i=10
# # row=df.iloc[i]
# # print(row)
# last_demand=df.loc[i-1,'Traffic_demand_1':'Traffic_demand_37']
# print(last_demand)
# buffer=df.iloc[i,3:40].values
# buffer=df.iloc[i,3:40].tolist()
# print(buffer)


'''----------------------------------判断数据集fitness是否正确-----------------------------------'''
# df = pd.read_csv('dataset_p_updated.csv')
#
# for i in range (0,5427):
#     row=df.iloc[i]
#     buffer=row['Buffer_1':'Buffer_37'].values
#     demand=row['Traffic_demand_1':'Traffic_demand_37'].values
#     Traffic_demand = demand + buffer
#     beampower=row['Power_1':'Power_37'].values
#
#     pu=np.zeros(37)
#     po=np.zeros(37)
#     bandCodes = np.ones(37)
#     interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=twta_band_num,bandBase=bandBase)
#     reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
#                                                     interFactor=interFactor)
#     band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
#     SINR = myutil.calculateSINR(linkbudget, reInterference, beampower, N0, band)
#     Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)    #返回值单位为Mbps
#
#     for j in range(Nb):
#         if (Traffic_demand[j] > Traffic_offer[j]):
#             pu[j] = Traffic_demand[j] - Traffic_offer[j]
#         if (Traffic_demand[j] < Traffic_offer[j]):
#             po[j] = Traffic_offer[j] - Traffic_demand[j]
#     usc = sum(pu)
#     opc = sum(po)
#     fitness = (opc + usc)/sum(Traffic_demand)
#     if fitness - row['Fitness'] > 1e-6 or fitness - row['Fitness'] < -1e-6:
#         print(fitness)
#         print(row['Fitness'])
#         print(i)
#

"""----------------------------------计算数据集的fitness并修正-----------------------------------"""
# df = pd.read_csv('data/dataset_p_train.csv')
#
# for i in range (0,shape(df)[0]):
#     row=df.iloc[i]
#     buffer=row['Buffer_1':'Buffer_37'].values
#     demand=row['Traffic_demand_1':'Traffic_demand_37'].values
#     Traffic_demand = demand + buffer
#     beampower=row['Power_1':'Power_37'].values
#
#     pu=np.zeros(37)
#     po=np.zeros(37)
#     bandCodes = np.ones(37)
#     interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=twta_band_num,bandBase=bandBase)
#     reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
#                                                     interFactor=interFactor)
#     band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
#     SINR = myutil.calculateSINR(linkbudget, reInterference, beampower, N0, band)
#     Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)    #返回值单位为Mbps
#
#     for j in range(Nb):
#         if (Traffic_demand[j] > Traffic_offer[j]):
#             pu[j] = Traffic_demand[j] - Traffic_offer[j]
#         if (Traffic_demand[j] < Traffic_offer[j]):
#             po[j] = Traffic_offer[j] - Traffic_demand[j]
#     usc = sum(pu)
#     opc = sum(po)
#     fitness = (opc + usc)/sum(Traffic_demand)
#     df.at[i,'Fitness'] = fitness
#     df.to_csv('data/dataset_p_train_2025_01_02.csv',index=False)


"""----------------------------------画request的散点图-----------------------------------"""
mat_data = scipy.io.loadmat('requests/request_240_1_0.2.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240_1_0.2']  # 替换为您在MAT文件中的变量名
# 计算每一行的和
column_sums = np.sum(data_matrix, axis=0)
# print(column_sums)
# 绘制图形
plt.figure(figsize=(20,12))
# plt.plot(range(0, new_request.shape[1]), column_sums, label='Column Sums')
plt.scatter(range(0,data_matrix.shape[1]), column_sums, label='Column Sums')
plt.show()

