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


power_factor = 100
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

batch_size = 128
num_workers = 0  # 对于Windows用户，这里应设置为0，否则会出现多线程错误
lr = 1e-4
epochs = 200

lambda_kl = 1e-6  # KL 散度权重
lambda_l2 = 1e-6

mat_data = scipy.io.loadmat('requests/request_240_1_0.5.mat')  # 替换为您的MAT文件路径
# mat_data = scipy.io.loadmat('request.mat')
# 获取数据矩阵
data_matrix = mat_data['request_240_1_0.5']  # 替换为您在MAT文件中的变量名
buffer = np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 用于微调模型，冻结非LoRA层参数，只训练LoRA层的A和B


df = pd.read_csv('data/dataset_p_tune_1_0.5.csv')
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

model = torch.load('model/model_p_20251017_pastState.pth', map_location=device,weights_only=False)

layers_to_replace = [
    # 'transformer1.self_attn.q_proj', 'transformer1.self_attn.k_proj', 'transformer1.self_attn.v_proj',
    # 'transformer1.self_attn.out_proj', 'transformer1.linear1', 'transformer1.linear2',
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
print(model)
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
criterion = nn.MSELoss()  # 这里使用均方误差损失，您可以根据您的任务选择合适的损失函数
# 定义优化器
optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 这里使用Adam优化器，您可以选择其他的优化器


BestMeanFitness= np.inf
BestTestLoss = np.inf
for epoch in range(epochs):
    model.train()  # 设置模型为训练模式
    train_loss = 0
    for Traffic_demand, last_traffic_demand, last_action, power in train_loader:
        Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
        power = power.float().to(device)  # 转换为Float类型
        last_traffic_demand = last_traffic_demand.float().to(device)
        last_action = last_action.float().to(device)
        # 前向传播
        outputs= model(Traffic_demand, last_traffic_demand, last_action)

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
        for Traffic_demand, last_traffic_demand, last_action, power in test_loader:
            Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
            power = power.float().to(device)  # 转换为Float类型
            last_traffic_demand = last_traffic_demand.float().to(device)
            last_action = last_action.float().to(device)
            # 前向传播
            outputs = model(Traffic_demand, last_traffic_demand, last_action)
            # 计算损失
            loss = criterion(outputs, power)
            test_loss += loss.item()

        # 计算平均测试损失
        test_loss = test_loss / len(test_loader)
        print(f'Epoch {epoch + 1}, Test Loss: {test_loss}')

    # 测试并计算平均适应度
    FitnessList = []
    buffer = np.zeros(37)
    lastState = torch.zeros(1, 37).to(device)  # 改为 tensor
    lastAction = torch.zeros(1, 37).to(device)  # 改为 tensor
    for i in range(0, 240):
        Traffic_demand = data_matrix[:, i]
        Traffic_demand = Traffic_demand + buffer
        Traffic_demand = Traffic_demand[np.newaxis, :]
        Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
        lastState = torch.tensor(lastState).float().to(device)
        lastAction = torch.tensor(lastAction).float().to(device)
        if lastState.dim() == 1:
            lastState = lastState.unsqueeze(0)
        if lastAction.dim() == 1:
            lastAction = lastAction.unsqueeze(0)
        power = model(Traffic_demand / 1000, lastState, lastAction)
        power = power[0].cpu().data.numpy() * power_factor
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
        band = np.ones(37) * 500
        SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
        Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
        for j in range(Nb):
            if (Traffic_demand[j] > Traffic_offer[j]):
                buffer[j] = Traffic_demand[j] - Traffic_offer[j]
                if buffer[j] > max_buffer:
                    buffer[j] = 0  # 缓冲数据过多，丢包
            else:
                buffer[j] = 0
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
        lastState = Traffic_demand / 1000
        lastAction = power / power_factor
        FitnessList.append(fitness)
    curMeanFitness = np.mean(FitnessList)
    if (curMeanFitness < BestMeanFitness):
        BestMeanFitness = curMeanFitness
        print('Epoch of BestMeanFitness:', epoch)
        # 保存模型
        torch.save(model, f'model/model_p_20251026_pastState_tuned_r512.pth')


model.eval()


tunedFitness = []
'''---------------------------------------------------微调完推理-------------------------------------------------------'''
mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
lastState = torch.zeros(1,37).to(device)  # 改为 tensor
lastAction = torch.zeros(1,37).to(device)  # 改为 tensor
for i in range(0, 240):
    print('i:', i)
    Traffic_demand = data_matrix[:, i]
    Traffic_demand = Traffic_demand + buffer
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    lastState = torch.tensor(lastState).float().to(device)
    lastAction = torch.tensor(lastAction).float().to(device)
    if lastState.dim() == 1:
        lastState = lastState.unsqueeze(0)
    if lastAction.dim() == 1:
        lastAction = lastAction.unsqueeze(0)
    power = model(Traffic_demand / 1000, lastState, lastAction)
    power = power[0].cpu().data.numpy() * power_factor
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
    band = np.ones(37) * 500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    for j in range(Nb):
        if (Traffic_demand[j] > Traffic_offer[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > max_buffer:
                buffer[j] = 0  # 缓冲数据过多，丢包
        else:
            buffer[j] = 0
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
    lastState = Traffic_demand / 1000
    lastAction = power / power_factor
    tunedFitness.append(fitness)
    print('stage1_fitness:', fitness)
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    print('-------------------')
    # time.sleep(2)

mat_data1 = scipy.io.loadmat('requests/request_240_1_0.5.mat')  # 替换为您的MAT文件路径
# mat_data = scipy.io.loadmat('request.mat')
# 获取数据矩阵
data_matrix1 = mat_data1['request_240_1_0.5']  # 替换为您在MAT文件中的变量名
buffer = np.zeros(37)
tunedFitness1 = []
lastState = torch.zeros(1,37).to(device)  # 改为 tensor
lastAction = torch.zeros(1,37).to(device)  # 改为 tensor
for i in range(0, 240):
    print('i:', i)
    Traffic_demand = data_matrix1[:, i]
    Traffic_demand = Traffic_demand + buffer
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    lastState = torch.tensor(lastState).float().to(device)
    lastAction = torch.tensor(lastAction).float().to(device)
    if lastState.dim() == 1:
        lastState = lastState.unsqueeze(0)
    if lastAction.dim() == 1:
        lastAction = lastAction.unsqueeze(0)
    power = model(Traffic_demand / 1000, lastState, lastAction)
    power = power[0].cpu().data.numpy() * power_factor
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
    band = np.ones(37) * 500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    for j in range(Nb):
        if (Traffic_demand[j] > Traffic_offer[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > max_buffer:
                buffer[j] = 0  # 缓冲数据过多，丢包
        else:
            buffer[j] = 0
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
    lastState = Traffic_demand / 1000
    lastAction = power / power_factor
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
# mean_tunedFitness = np.mean(tunedFitness)
# print('mean_tunedFitness:',mean_tunedFitness)
#
# # Plotting the line graph of untunedFitness
# plt.figure(figsize=(10, 6))
# # plt.plot(tunedFitness, label='Tuned Fitness')
# plt.scatter(range(0,len(tunedFitness)),tunedFitness, label='Tuned Fitness')
# plt.ylim(0, 0.3)
# plt.title('Tuned Fitness')
# plt.xlabel('slot')
# plt.ylabel('Fitness')
# plt.legend()
# plt.grid(True)
# plt.show()
