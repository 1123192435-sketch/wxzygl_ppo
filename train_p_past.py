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
from myTransformer import PastStateActionTransformer
from Constants import *
from torchinfo import summary

max_buffer = 300
seed = 42
np.random.seed(seed)  # 设置 NumPy 的随机种子
torch.manual_seed(seed)  # 设置 PyTorch 的随机种子
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)  # 设置 GPU 的随机种子
    torch.cuda.manual_seed_all(seed)  # 如果有多个 GPU，设置所有 GPU 的随机种子


bandBase=[]
twta_band_num=1
band_limitation= 511
total_power_limitation= 2000
single_power_limitation= 100
BandCodes=np.ones(37)
bandInterval=500

power_factor = 100

batch_size = 128
num_workers = 0  # 对于Windows用户，这里应设置为0，否则会出现多线程错误
lr = 1e-4
epochs = 500

mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

#模型初步训练和一阶段推理（未微调）

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
#训练和测试集
df = pd.read_csv('data/dataset_p_train.csv')
# print(df)
train_df, test_df = train_test_split(df, test_size=0.1)
# print('train_df:',train_df)
# print('test_df:',test_df)

class Dataset_pb(Dataset):
    def __init__(self, df):
        self.df = df
        self.buffers = df.loc[:, 'Buffer_1':'Buffer_37'].values
        self.demands = df.loc[:, 'Traffic_demand_1':'Traffic_demand_37'].values
        self.powers = df.loc[:, 'Power_1':'Power_37'].values / power_factor
        # 计算当前时刻的流量需求（缓冲区+当前需求）
        self.Traffic_demand = (self.buffers + self.demands) / 1000

    def __len__(self):
        return len(self.buffers)

    def __getitem__(self, idx):
        # 当前时刻的流量需求
        current_traffic_demand = self.Traffic_demand[idx]

        # 上一时刻的流量需求和动作
        if idx > 0:
            # 如果不是第一个样本，则使用上一个时刻的数据
            last_traffic_demand = self.Traffic_demand[idx - 1]
            last_action = self.powers[idx - 1]
        else:
            # 如果是第一个样本，则使用零填充
            last_traffic_demand = np.zeros(37, dtype=np.float32)
            last_action = np.zeros(37, dtype=np.float32)

        target_action = self.powers[idx]

        return (
            torch.FloatTensor(current_traffic_demand),
            torch.FloatTensor(last_traffic_demand),
            torch.FloatTensor(last_action),
            torch.FloatTensor(target_action)
        )


train_dataset = Dataset_pb(train_df)
test_dataset = Dataset_pb(test_df)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)



model = PastStateActionTransformer(1, 2048)
# model = torch.load('model_p.pth')
# model = torch.load('model_p.pth', map_location=torch.device('cpu'))
model=model.to(device)
print(model)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")


# 定义损失函数
criterion = nn.MSELoss()  # 这里使用均方误差损失，您可以根据您的任务选择合适的损失函数
# 定义优化器
optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 这里使用Adam优化器，您可以选择其他的优化器

'''---------------------------------------------------训练模型-------------------------------------------------------'''
BestMeanFitness= np.inf
BestTestLoss = np.inf

# for epoch in range(epochs):
#     model.train()  # 设置模型为训练模式
#     train_loss = 0
#     for Traffic_demand, last_traffic_demand, last_action, power in train_loader:
#         Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#         power = power.float().to(device)  # 转换为Float类型
#         last_traffic_demand = last_traffic_demand.float().to(device)
#         last_action = last_action.float().to(device)
#         # 前向传播
#         outputs= model(Traffic_demand, last_traffic_demand, last_action)
#         # 计算损失
#         loss = criterion(outputs, power)
#         # 反向传播和优化
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item()
#
#     # 计算平均训练损失
#     train_loss = train_loss / len(train_loader)
#     print(f'Epoch {epoch+1}, Train Loss: {train_loss}')
#
#     model.eval()  # 设置模型为评估模式
#     with torch.no_grad():  # 在评估模式下，不计算梯度
#         test_loss = 0
#         for Traffic_demand, last_traffic_demand, last_action, power in test_loader:
#             Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#             power = power.float().to(device)  # 转换为Float类型
#             last_traffic_demand = last_traffic_demand.float().to(device)
#             last_action = last_action.float().to(device)
#
#             # 前向传播
#             outputs= model(Traffic_demand, last_traffic_demand, last_action)
#             # 计算损失
#             loss = criterion(outputs, power)
#             test_loss += loss.item()
#
#         # 计算平均测试损失
#         test_loss = test_loss / len(test_loader)
#         print(f'Epoch {epoch+1}, Test Loss: {test_loss}')
#
#     # if test_loss < BestTestLoss:
#     #     BestTestLoss = test_loss
#     #     print('Epoch of BestTestLoss:', epoch+1)
#     #     # 保存模型
#     #     torch.save(model,'model/model_p_20250526.pth')
#
#
#     # 测试并计算平均适应度
#     FitnessList = []
#     Buffer = np.zeros(37)
#     lastState = np.zeros(37)
#     lastAction = np.zeros(37)
#     for i in range(0, 240):
#         Traffic_demand = (data_matrix[:, i] + Buffer)
#         Traffic_demand = Traffic_demand[np.newaxis, :]
#         Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
#         lastState = torch.tensor(lastState).float().to(device)
#         lastAction = torch.tensor(lastAction).float().to(device)
#         if lastState.dim() == 1:
#             lastState = lastState.unsqueeze(0)  # (1, 37)
#         if lastAction.dim() == 1:
#             lastAction = lastAction.unsqueeze(0)  # (1, 37)
#
#         power = model(Traffic_demand/1000, lastState, lastAction)
#         power = power[0].cpu().data.numpy() * power_factor
#         for j in range(Nb):
#             if power[j] > single_power_limitation:
#                 power[j] = single_power_limitation
#             if power[j] <= 0:
#                 power[j] = 1
#         if sum(power[0:Nb]) > total_power_limitation:
#             for k in range(Nb):
#                 power[k] = math.floor(power[k] * total_power_limitation / sum(power[0:Nb]))
#         interFactor = np.ones((Nb, Nb))
#         reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
#                                                       interFactor=interFactor)
#         band = np.ones(37) * 500
#         SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
#         Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
#         Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
#         for j in range(Nb):
#             if (Traffic_demand[j] > Traffic_offer[j]):
#                 Buffer[j] = Traffic_demand[j] - Traffic_offer[j]
#                 if Buffer[j] > max_buffer:
#                     Buffer[j] = 0  # 缓冲数据过多，丢包
#             else:
#                 Buffer[j] = 0
#         Pu = np.zeros(Nb)
#         Po = np.zeros(Nb)
#         for j in range(37):
#             if (Traffic_demand[j] > Traffic_offer[j]):
#                 Pu[j] = Traffic_demand[j] - Traffic_offer[j]
#             else:
#                 Po[j] = Traffic_offer[j] - Traffic_demand[j]
#         USC = sum(Pu)
#         OPC = sum(Po)
#         fitness = (USC + OPC) / sum(Traffic_demand)
#         FitnessList.append(fitness)
#
#         lastState = Traffic_demand/1000
#         lastAction = power/power_factor
#     curMeanFitness = np.mean(FitnessList)
#     if(curMeanFitness < BestMeanFitness):
#         BestMeanFitness = curMeanFitness
#         print('Epoch of BestMeanFitness:', epoch+1)
#         # 保存模型
#         torch.save(model,'model/model_p_20251017_pastState.pth')




'''---------------------------------------------------在本机加载推理用的-------------------------------------------------------'''
model = torch.load('model/model_p_20251017_pastState.pth', map_location=device,weights_only=False)
# summary(model, input_size=(1, 37))  # 输入维度: (batch_size, seq_len)
model.eval()




pretrainedFitness = []
Buffer=np.zeros(37)
'''---------------------------------------------------训练完初步推理-------------------------------------------------------'''
start_time = time.time()
lastState = torch.zeros(1,37).to(device)  # 改为 tensor
lastAction = torch.zeros(1,37).to(device)  # 改为 tensor
Return = 0
for i in range(0,240):
    print('i',i)
    Traffic_demand = (data_matrix[:,i]+Buffer)
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    lastState = torch.tensor(lastState).float().to(device)
    lastAction = torch.tensor(lastAction).float().to(device)
    if lastState.dim() == 1:
        lastState = lastState.unsqueeze(0)
    if lastAction.dim() == 1:
        lastAction = lastAction.unsqueeze(0)
    power = model(Traffic_demand/1000, lastState, lastAction)
    power = power[0].cpu().data.numpy()*power_factor
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for k in range (Nb):
            power[k] = math.floor(power[k] * total_power_limitation / sum(power[0:Nb]))
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                   interFactor=interFactor)
    band = np.ones(37)*500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    for j in range(Nb):
        if (Traffic_demand[j] > Traffic_offer[j]):
            Buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if Buffer[j] > max_buffer:
                Buffer[j] = 0  # 缓冲数据过多，丢包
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
    lastState = Traffic_demand/1000
    lastAction = power/power_factor
    Return += max(0, 1- fitness)
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    print('-------------------')
    # time.sleep(2)

'''--------------------------------------------------画各个时刻适应度图----------------------------------------------------'''
mean_pretrainedFitness = np.mean(pretrainedFitness)
print(f"Mean of Pretrained Fitness: {mean_pretrainedFitness}")

print(f"Return: {Return}")

end_time = time.time()
time_cost = end_time - start_time
print(f"Time cost: {time_cost}")

# Plotting the line graph of untunedFitness
plt.figure(figsize=(10, 6))
# plt.plot(pretrainedFitness, label='Pretrained Fitness')
plt.scatter(range(0,len(pretrainedFitness)),pretrainedFitness, label='Pretrained Fitness')
plt.ylim(0, 0.3)
plt.title('Pretrained Fitness')
plt.xlabel('slot')
plt.ylabel('Fitness')
plt.legend()
plt.grid(True)
plt.show()