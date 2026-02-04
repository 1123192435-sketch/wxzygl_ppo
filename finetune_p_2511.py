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
from myTransformer import TransformerModel, LoRALayer, replace_with_lora_and_freeze
from Constants import *
import torch.nn.functional as F



max_buffer = 0


seed = 42
np.random.seed(seed)  # 设置 NumPy 的随机种子
torch.manual_seed(seed)  # 设置 PyTorch 的随机种子
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)  # 设置 GPU 的随机种子
    torch.cuda.manual_seed_all(seed)  # 如果有多个 GPU，设置所有 GPU 的随机种子

bandBase = []
twta_band_num = 1
band_limitation = 511
total_power_limitation = 2000
single_power_limitation = 100
BandCodes = np.ones(37)
bandInterval = 500
curBand = 700
batch_size = 128
num_workers = 0  # 对于Windows用户，这里应设置为0，否则会出现多线程错误
lr = 1e-4
epochs = 200


mat_data = scipy.io.loadmat('requests/request_240_1_0.5.mat')  # 替换为您的MAT文件路径
# mat_data = scipy.io.loadmat('request.mat')
# 获取数据矩阵
data_matrix = mat_data['request_240_1_0.5']  # 替换为您在MAT文件中的变量名
Buffer = np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 用于微调模型，冻结非LoRA层参数，只训练LoRA层的A和B


df = pd.read_csv('data/dataset_700_request_240_1_0.5_tune1.csv')
# print(df)
train_df, test_df = train_test_split(df, test_size=0.1)


# print('train_df:',train_df)
# print('test_df:',test_df)

class Dataset_pb(Dataset):
    def __init__(self, df):
        self.df = df
        self.buffers = df.loc[:,'Buffer_1':'Buffer_37'].values
        self.demands = df.loc[:,'Traffic_demand_1':'Traffic_demand_37'].values
        self.powers = df.loc[:,'Power_1':'Power_37'].values/100
        self.bands = df.loc[:, 'Band'].values/bandInterval
        self.Traffic_demand = (self.buffers+self.demands)/1000
    def __len__(self):
        return len(self.buffers)

    def __getitem__(self, idx):
        Traffic_demand = self.Traffic_demand[idx]
        power = self.powers[idx]
        power = np.array(power)
        band = self.bands[idx]
        return Traffic_demand, band, power


train_dataset = Dataset_pb(train_df)
test_dataset = Dataset_pb(test_df)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

model = torch.load('model/model_p_20251111.pth', map_location=device,weights_only=False)


layers_to_replace = [
    'transformer1.self_attn.q_proj', 'transformer1.self_attn.k_proj', 'transformer1.self_attn.v_proj',
    'transformer1.self_attn.out_proj', 'transformer1.linear1', 'transformer1.linear2',
    'transformer2.self_attn.q_proj', 'transformer2.self_attn.k_proj', 'transformer2.self_attn.v_proj',
    'transformer2.self_attn.out_proj', 'transformer2.linear1', 'transformer2.linear2',
    'transformer3.self_attn.q_proj', 'transformer3.self_attn.k_proj', 'transformer3.self_attn.v_proj',
    'transformer3.self_attn.out_proj', 'transformer3.linear1', 'transformer3.linear2',
    'transformer4.self_attn.q_proj', 'transformer4.self_attn.k_proj', 'transformer4.self_attn.v_proj',
    'transformer4.self_attn.out_proj', 'transformer4.linear1', 'transformer4.linear2',
    'transformer5.self_attn.q_proj', 'transformer5.self_attn.k_proj', 'transformer5.self_attn.v_proj',
    'transformer5.self_attn.out_proj', 'transformer5.linear1', 'transformer5.linear2',
    'transformer6.self_attn.q_proj', 'transformer6.self_attn.k_proj', 'transformer6.self_attn.v_proj',
    'transformer6.self_attn.out_proj', 'transformer6.linear1', 'transformer6.linear2',
    'layer4']
model = replace_with_lora_and_freeze(model, layers_to_replace, rank=512, alpha=512)

# 冻结模型的所有参数
for param in model.parameters():
    param.requires_grad = False

# 允许训练LoRALayer的A和B
for name, module in model.named_modules():
    if isinstance(module, LoRALayer):
        module.A.requires_grad = True
        module.B.requires_grad = True

# 允许训练原始模型的layer5
for name, param in model.layer5.named_parameters():
    param.requires_grad = True

for name, param in model.named_parameters():
    if param.requires_grad:
        print(name)

model = model.to(device)

# 定义损失函数
criterion = nn.MSELoss()  # 这里使用均方误差损失
# 定义优化器
optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 这里使用Adam优化器


BestMeanFitness= np.inf
BestTestLoss = np.inf
for epoch in range(epochs):
    model.train()  # 设置模型为训练模式
    train_loss = 0
    for Traffic_demand, band, power in train_loader:
        Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
        power = power.float().to(device)  # 转换为Float类型
        band = band.float().to(device).unsqueeze(-1)
        # 前向传播
        outputs = model(Traffic_demand, band)

        loss = criterion(outputs, power)
        # loss = criterion(outputs, power) + l2_loss * lambda_l2
        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # 计算平均训练损失
    train_loss = train_loss / len(train_loader)
    print(f'Epoch {epoch + 1}, Train Loss: {train_loss}')

    # 更新 A_prev 和 B_prev
    for module in model.modules():
        if isinstance(module, LoRALayer):
            module.update_prev_params()

    model.eval()  # 设置模型为评估模式
    with torch.no_grad():  # 在评估模式下，不计算梯度
        test_loss = 0
        for Traffic_demand, band, power in test_loader:
            Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
            power = power.float().to(device)  # 转换为Float类型
            band = band.float().to(device).unsqueeze(-1)
            # 前向传播
            outputs = model(Traffic_demand, band)
            # 计算损失
            loss = criterion(outputs, power)
            test_loss += loss.item()

        # 计算平均测试损失
        test_loss = test_loss / len(test_loader)
        print(f'Epoch {epoch + 1}, Test Loss: {test_loss}')

    # 测试并计算平均适应度
    FitnessList = []
    Buffer = np.zeros(37)
    for i in range(0, 240):
        Traffic_demand = (data_matrix[:, i] + Buffer)
        Traffic_demand = Traffic_demand[np.newaxis, :]
        Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
        band = curBand / bandInterval
        band = torch.tensor([[band]]).float().to(device)
        power = model(Traffic_demand / 1000, band)
        power = power[0].cpu().data.numpy() * 100
        for j in range(Nb):
            if power[j] > single_power_limitation:
                power[j] = single_power_limitation
            if power[j] <= 0:
                power[j] = 1
        if sum(power[0:Nb]) > total_power_limitation:
            for k in range(Nb):
                power[k] = math.floor(power[k] * total_power_limitation / sum(power[0:Nb]))
        interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                      interFactor=interFactor)
        band = np.ones(37)*curBand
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
        FitnessList.append(fitness)
    curMeanFitness = np.mean(FitnessList)
    if (curMeanFitness < BestMeanFitness):
        BestMeanFitness = curMeanFitness
        print('Epoch of BestMeanFitness:', epoch)
        # 保存模型
        torch.save(model, f'model/model_p_20251111_tuned.pth')

model.eval()


tunedFitness = []
'''---------------------------------------------------微调完推理-------------------------------------------------------'''
torch.load(f'model/model_p_20251111_tuned.pth', map_location=device,weights_only=False)
mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# mat_data = scipy.io.loadmat('request.mat')
# 获取数据矩阵
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
for i in range(0, 240):
    print('i:', i)
    Traffic_demand = (data_matrix[:, i] + Buffer)
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    band = curBand / bandInterval
    band = torch.tensor([[band]]).float().to(device)
    power = model(Traffic_demand / 1000, band)
    power = power[0].cpu().data.numpy() * 100
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for j in range(Nb):
            power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))
    # print('power:',power)
    # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
    #                                            bandBase=bandBase)
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    # band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    band = np.ones(37) * curBand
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
    tunedFitness.append(fitness)
    print('stage1_fitness:', fitness)
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    print('-------------------')
    # time.sleep(2)

mat_data1 = scipy.io.loadmat('requests/request_240_1_0.5.mat')  # 替换为您的MAT文件路径
# mat_data = scipy.io.loadmat('request.mat')
# 获取数据矩阵
data_matrix1 = mat_data1['request_240_1_0.5']  # 替换为您在MAT文件中的变量名
Buffer = np.zeros(37)
tunedFitness1 = []
for i in range(0, 240):
    print('i:', i)
    Traffic_demand = (data_matrix1[:, i] + Buffer)
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    band = curBand / bandInterval
    band = torch.tensor([[band]]).float().to(device)
    power = model(Traffic_demand / 1000, band)
    power = power[0].cpu().data.numpy() * 100
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for j in range(Nb):
            power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))
    # print('power:',power)
    # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
    #                                            bandBase=bandBase)
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    # band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    band = np.ones(37) * curBand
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
    tunedFitness1.append(fitness)
    print('stage1_fitness:', fitness)
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    print('-------------------')
    # time.sleep(2)

mean_tunedFitness = np.mean(tunedFitness)
print('mean_tunedFitness:', mean_tunedFitness)
mean_tunedFitness1 = np.mean(tunedFitness1)
print('mean_tunedFitness:', mean_tunedFitness1)
'''--------------------------------------------------画各个时刻适应度图----------------------------------------------------'''
mean_tunedFitness = np.mean(tunedFitness)
print('mean_tunedFitness:',mean_tunedFitness)

# Plotting the line graph of untunedFitness
plt.figure(figsize=(10, 6))
# plt.plot(tunedFitness, label='Tuned Fitness')
plt.scatter(range(0,len(tunedFitness)),tunedFitness, label='Tuned Fitness')
plt.ylim(0, 0.3)
plt.title('Tuned Fitness')
plt.xlabel('slot')
plt.ylabel('Fitness')
plt.legend()
plt.grid(True)
plt.show()
