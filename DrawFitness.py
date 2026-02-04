import time

import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import myutil
from sklearn.model_selection import train_test_split
import math
from myutil import DrawDemandAndOffer
from myTransformer import TransformerModel
from Constants import *
from torchinfo import summary

bandBase=[]
twta_band_num=1
band_limitation= 511
total_power_limitation= 2000
single_power_limitation= 100
BandCodes=np.ones(37)
bandInterval=500

batch_size = 128
num_workers = 0  # 对于Windows用户，这里应设置为0，否则会出现多线程错误



# model_fitness_list = np.loadtxt('images/fitness/lists/预训练_原始model_fitness_list.txt', delimiter=',')
#
# # Load heuristic_algorithm_fitness_list from the text file
# heuristic_algorithm_fitness_list = np.loadtxt('images/fitness/lists/预训练_原始heuristic_algorithm_fitness_list.txt', delimiter=',')
#
# plt.figure(figsize=(10, 6))
# plt.plot(model_fitness_list, label='Model', linestyle='solid')
# plt.plot(heuristic_algorithm_fitness_list, label='Heuristic algorithm', linestyle='dashdot')
# plt.xlabel('Slot')
# plt.ylabel('MR')
# plt.legend(loc='upper right')
# plt.grid(True)
# plt.show()
#
# mean_stage1_fitness = np.mean(model_fitness_list)
# mean_stage2_fitness = np.mean(heuristic_algorithm_fitness_list)



'''----------------------------------------以下是本机加载模型直接推理画图----------------------------------'''

#模型初步训练和一阶段推理（未微调）

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#训练和测试集
df = pd.read_csv('data/dataset_p_train.csv')
# print(df)
train_df, test_df = train_test_split(df, test_size=0.2)
# print('train_df:',train_df)
# print('test_df:',test_df)

class Dataset_pb(Dataset):
    def __init__(self, df):
        self.df = df
        self.buffers = df.loc[:,'Buffer_1':'Buffer_37'].values
        self.demands = df.loc[:,'Traffic_demand_1':'Traffic_demand_37'].values
        self.powers = df.loc[:,'Power_1':'Power_37'].values/100
        self.Traffic_demand = (self.buffers+self.demands)/1000
    def __len__(self):
        return len(self.buffers)

    def __getitem__(self, idx):
        Traffic_demand = self.Traffic_demand[idx]
        power = self.powers[idx]
        power = np.array(power)
        return Traffic_demand, power

train_dataset = Dataset_pb(train_df)
test_dataset = Dataset_pb(test_df)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


'''---------------------------------------------------在本机加载推理用的-------------------------------------------------------'''
model = torch.load('model/model_p_20250606_2trans.pth', map_location=device,weights_only=False)
summary(model, input_size=(1, 37))  # 输入维度: (batch_size, seq_len)
model.eval()


mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
Buffer=np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

pretrainedFitness = []
'''---------------------------------------------------训练完初步推理-------------------------------------------------------'''
for i in range(0,240):
    print('i',i)
    Traffic_demand = (data_matrix[:,i]+Buffer)
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    power = model(Traffic_demand/1000)
    power = power[0].cpu().data.numpy()*100
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for k in range (Nb):
            power[k] = math.floor(power[k] * total_power_limitation / sum(power[0:Nb]))
    # print('power:',power)
    interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
                                               bandBase=bandBase)
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                   interFactor=interFactor)
    band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    # print('band:', band)
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    for j in range(Nb):
        if (Traffic_demand[j] > Traffic_offer[j]):
            Buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if Buffer[j] > 200:
                Buffer[j] = Buffer[j] - 200  # 缓冲数据过多，丢包
        else:
            Buffer[j] = 0
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            Pu[j] = Traffic_demand[j] - Traffic_offer[j]
        else:
            Po[j] = Traffic_offer[j] - Traffic_demand[j]
    USC = sum(Pu)
    OPC = sum(Po)
    fitness = (USC + OPC) / sum(Traffic_demand)
    print('stage1_fitness:', fitness)
    pretrainedFitness.append(fitness)
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    print('-------------------')
    # time.sleep(2)

'''--------------------------------------------------画各个时刻适应度图----------------------------------------------------'''
mean_pretrainedFitness = np.mean(pretrainedFitness)
print(f"Mean of Pretrained Fitness: {mean_pretrainedFitness}")

# Plotting the line graph of untunedFitness
plt.figure(figsize=(10, 6))
plt.plot(pretrainedFitness, label='Objective Function')
# plt.scatter(range(0,len(pretrainedFitness)),pretrainedFitness, label='Pretrained Fitness')
plt.ylim(0, 0.2)
plt.xlabel('slot')
plt.ylabel('Objective Function')
plt.legend()
plt.grid(True)
plt.show()