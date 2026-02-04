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
from myTransformer import DecisionTransformer
from Constants import *
from StateBuffer import StateBuffer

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

power_factor = 1

batch_size = 64
num_workers = 0  # 对于Windows用户，这里应设置为0，否则会出现多线程错误
lr = 1e-4
epochs = 2000

seq_length=2
max_buffer = 0

mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

#模型初步训练和一阶段推理（未微调）

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
#训练和测试集
df = pd.read_csv('data/dataset_p_240.csv')
# print(df)
train_df, test_df = train_test_split(df, test_size=0.2)
# print('train_df:',train_df)
# print('test_df:',test_df)

class DT_Dataset(Dataset):
    def __init__(self, df, seq_length=2):  # 修改序列长度为2
        self.df = df
        self.seq_length = seq_length

        # 提取缓冲区数据 (Buffer_1 到 Buffer_37)
        self.buffers = df.loc[:, 'Buffer_1':'Buffer_37'].values
        # 提取流量需求数据 (Traffic_demand_1 到 Traffic_demand_37)
        self.demands = df.loc[:, 'Traffic_demand_1':'Traffic_demand_37'].values
        # 提取功率分配数据 (Power_1 到 Power_37)
        self.powers = df.loc[:, 'Power_1':'Power_37'].values / power_factor
        # 提取Return_to_go数据
        self.return_to_go_values = df['Return_to_go'].values

        # 计算状态: 流量需求和缓冲区的和
        self.states = (self.demands + self.buffers) / 1000

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 确保索引在有效范围内
        if idx >= len(self.df):
            raise IndexError("Index out of range")

        # 计算起始索引（向后查找seq_length个时间步）
        start_idx = max(0, idx - self.seq_length + 1)

        # 构建序列数据
        # states: 从 start_idx 到 idx 的状态 [s_{t-1}, s_t]
        states = self.states[start_idx:idx + 1]  # (实际长度, 37)
        # actions: 从 start_idx 到 idx-1 的动作 [a_{t-1}]
        actions = self.powers[start_idx:idx]  # (实际长度-1, 37)
        # return_to_go: 从 start_idx 到 idx 的累积奖励 [R_{t-1}, R_t]
        return_to_go = self.return_to_go_values[start_idx:idx + 1]  # (实际长度,)
        # timesteps: 时间步序列 [t-1, t]
        timesteps = np.arange(start_idx + 1, idx + 2)  # (实际长度,)

        # 如果序列长度不足seq_length，用0填充到前面
        if len(states) < self.seq_length:
            pad_length = self.seq_length - len(states)
            # 填充states
            states_pad = np.zeros((pad_length, 37))
            states = np.concatenate([states_pad, states], axis=0)

        # 填充return_to_go
        if len(return_to_go) < self.seq_length:
            pad_length = self.seq_length - len(return_to_go)
            return_to_go_pad = np.zeros((pad_length,))
            return_to_go = np.concatenate([return_to_go_pad, return_to_go])

        # 填充timesteps
        if len(timesteps) < self.seq_length:
            pad_length = self.seq_length - len(timesteps)
            timesteps_pad = np.zeros(pad_length)
            timesteps = np.concatenate([timesteps_pad, timesteps])

        # 处理actions序列，使其长度为seq_length-1（即1个动作）
        if len(actions) < self.seq_length - 1:
            # 如果动作序列不足，在末尾填充零
            pad_length = (self.seq_length - 1) - len(actions)
            actions_pad = np.zeros((pad_length, 37))
            actions = np.concatenate([actions, actions_pad], axis=0)
        elif len(actions) > self.seq_length - 1:
            # 如果动作序列过长，截取最后seq_length-1个
            actions = actions[-(self.seq_length - 1):]

        # 获取当前时间步的目标动作（用于计算MSE损失）
        target_action = self.powers[idx]

        return (
            torch.FloatTensor(states),
            torch.FloatTensor(actions),
            torch.FloatTensor(return_to_go[:, np.newaxis]),  # 增加维度以匹配模型输入要求
            torch.LongTensor(timesteps),
            torch.FloatTensor(target_action)
        )


train_dataset = DT_Dataset(df)
test_dataset = DT_Dataset(test_df)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)



model = DecisionTransformer(
    state_dim=37,      # 状态维度
    act_dim=37,        # 动作维度
    hidden_dim=2048,    # 隐藏层维度
    n_layer=8,         # Transformer层数
    n_head=8,          # 注意力头数
    n_inner=4096       # 前馈网络维度
)
model=model.to(device)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(model)


# 定义损失函数
criterion = nn.MSELoss()  # 这里使用均方误差损失，您可以根据您的任务选择合适的损失函数
# 定义优化器
optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 这里使用Adam优化器，您可以选择其他的优化器

'''---------------------------------------------------训练模型-------------------------------------------------------'''

BestMeanFitness= np.inf
BestTestLoss = np.inf
for epoch in range(epochs):
    model.train()  # 设置模型为训练模式
    train_loss = 0
    for states, actions, return_to_go, timesteps, target_actions in train_loader:
        states = states.float().to(device)
        actions = actions.float().to(device)
        return_to_go = return_to_go.float().to(device)
        timesteps = timesteps.to(device)
        target_actions = target_actions.float().to(device)

        # 前向传播
        action_preds = model(states, actions, return_to_go, timesteps)

        # 计算动作预测的MSE损失
        # 使用模型预测的最后一个时间步的动作与目标动作计算损失
        loss = criterion(action_preds[:, -1, :], target_actions)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # 计算平均训练损失
    train_loss = train_loss / len(train_loader)
    print(f'Epoch {epoch + 1}, Train Loss: {train_loss}')

    # model.eval()
    # with torch.no_grad():
    #     test_loss = 0
    #     for states, actions, return_to_go, timesteps, target_actions in test_loader:
    #         states = states.float().to(device)
    #         actions = actions.float().to(device)
    #         return_to_go = return_to_go.float().to(device)
    #         timesteps = timesteps.to(device)
    #         target_actions = target_actions.float().to(device)
    #
    #         # 前向传播
    #         action_preds = model(states, actions, return_to_go, timesteps)
    #
    #         # 计算动作预测的MSE损失
    #         # 使用模型预测的最后一个时间步的动作与目标动作计算损失
    #         loss = criterion(action_preds[:, -1, :], target_actions)
    #         test_loss += loss.item()
    #
    #     # 计算平均测试损失
    #     test_loss = test_loss / len(test_loader)
    #     print(f'Epoch {epoch + 1}, Test Loss: {test_loss}')
    #
    # if test_loss < BestTestLoss:
    #     BestTestLoss = test_loss
    #     print('Epoch of BestTestLoss:', epoch+1)
    #     # 保存模型
    #     torch.save(model,'model/model_p_20251012_p10.pth')

    # 测试并计算平均适应度
    model.eval()
    FitnessList = []
    buffer = np.zeros(37)
    state_buffer = StateBuffer(max_length=seq_length)  # 与训练时的序列长度一致
    for i in range(0, 240):
        Traffic_demand = data_matrix[:, i]
        Traffic_demand = Traffic_demand + buffer

        # 构造输入序列
        current_state = Traffic_demand / 1000  # 归一化处理

        # 如果缓冲区为空，使用零初始化历史数据
        if len(state_buffer) == 0:
            # 添加足够的初始数据，初始return-to-go设为240
            for j in range(state_buffer.max_length):
                dummy_state = np.zeros(37)
                dummy_action = np.zeros(37)
                # 初始return-to-go为240递减序列
                initial_return_to_go = np.array([240 - (state_buffer.max_length - 1 - j)])
                state_buffer.add(dummy_state, dummy_action, initial_return_to_go, j)
            # 更新最后一个状态
            state_buffer.states[-1] = current_state

        # 获取历史序列数据
        states_seq, actions_seq, return_to_go_seq, timesteps_seq = state_buffer.get_sequence()

        # 转换为tensor并移动到设备
        states_tensor = torch.tensor(states_seq, dtype=torch.float32).unsqueeze(0).to(device)  # (1, seq_len, 37)
        actions_tensor = torch.tensor(actions_seq, dtype=torch.float32).unsqueeze(0).to(device)  # (1, seq_len, 37)
        return_to_go_tensor = torch.tensor(return_to_go_seq, dtype=torch.float32).unsqueeze(0).to(
            device)  # (1, seq_len, 1)
        timesteps_tensor = torch.tensor(timesteps_seq, dtype=torch.long).unsqueeze(0).to(device)  # (1, seq_len)

        # 模型推理
        with torch.no_grad():
            action_preds = model(states_tensor, actions_tensor, return_to_go_tensor, timesteps_tensor)
            power = action_preds[0, -1].cpu().numpy() * power_factor  # 取最后一个时间步的预测结果

        # 功率限制处理
        for j in range(Nb):
            if power[j] > single_power_limitation:
                power[j] = single_power_limitation
            if power[j] <= 0:
                power[j] = 1
        if sum(power[0:Nb]) > total_power_limitation:
            for k in range(Nb):
                power[k] = math.floor(power[k] * total_power_limitation / sum(power[0:Nb]))

        # 计算干扰和容量
        interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                      interFactor=interFactor)
        band = np.ones(37) * 500
        SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)

        # 更新缓冲区
        for j in range(Nb):
            if (Traffic_demand[j] > Traffic_offer[j]):
                buffer[j] = Traffic_demand[j] - Traffic_offer[j]
                if buffer[j] > max_buffer:
                    buffer[j] = buffer[j] - max_buffer  # 缓冲数据过多，丢包
            else:
                buffer[j] = 0

        # 计算性能指标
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

        # 将当前状态、动作和奖励添加到缓冲区，为下一步推理做准备
        current_action = power / power_factor
        current_reward = np.array([abs(1 - fitness)])  # 使用当前适应度的绝对值作为即时奖励
        # 计算return-to-go: 总奖励240减去已使用的步数和当前步的奖励
        steps_remaining = 240 - i - 1 - current_reward[0]
        current_return_to_go = np.array([steps_remaining])
        state_buffer.add(current_state, current_action, current_return_to_go, i)

    FitnessList.append(fitness)

    curMeanFitness = np.mean(FitnessList)
    if (curMeanFitness < BestMeanFitness):
        BestMeanFitness = curMeanFitness
        print('Epoch of BestMeanFitness:', epoch + 1)
        # 保存模型
        torch.save(model, 'model/model_p_20251012_p10.pth')


'''---------------------------------------------------在本机加载推理用的-------------------------------------------------------'''
# 在推理部分修改模型加载代码
model = torch.load('model/model_p_20251012_p10.pth', map_location=device, weights_only=False)
model.eval()

pretrainedFitness = []
buffer = np.zeros(37)
state_buffer = StateBuffer(max_length=seq_length)  # 与训练时的序列长度一致
finalReturn = 0
'''---------------------------------------------------训练完初步推理-------------------------------------------------------'''
start_time = time.time()
for i in range(0, 240):
    print('i', i)
    Traffic_demand = data_matrix[:, i]
    Traffic_demand = Traffic_demand + buffer

    # 构造输入序列
    current_state = Traffic_demand / 1000  # 归一化处理

    # 如果缓冲区为空，使用零初始化历史数据
    if len(state_buffer) == 0:
        # 添加足够的初始数据，初始return-to-go设为240
        for j in range(state_buffer.max_length):
            dummy_state = np.zeros(37)
            dummy_action = np.zeros(37)
            # 初始return-to-go为240递减序列
            initial_return_to_go = np.array([240 - (state_buffer.max_length - 1 - j)])
            state_buffer.add(dummy_state, dummy_action, initial_return_to_go, j)
        # 更新最后一个状态
        state_buffer.states[-1] = current_state

    # 获取历史序列数据
    states_seq, actions_seq, return_to_go_seq, timesteps_seq = state_buffer.get_sequence()

    # 转换为tensor并移动到设备
    states_tensor = torch.tensor(states_seq, dtype=torch.float32).unsqueeze(0).to(device)  # (1, seq_len, 37)
    actions_tensor = torch.tensor(actions_seq, dtype=torch.float32).unsqueeze(0).to(device)  # (1, seq_len, 37)
    return_to_go_tensor = torch.tensor(return_to_go_seq, dtype=torch.float32).unsqueeze(0).to(
        device)  # (1, seq_len, 1)
    timesteps_tensor = torch.tensor(timesteps_seq, dtype=torch.long).unsqueeze(0).to(device)  # (1, seq_len)

    # 模型推理
    with torch.no_grad():
        action_preds = model(states_tensor, actions_tensor, return_to_go_tensor, timesteps_tensor)
        power = action_preds[0, -1].cpu().numpy() * power_factor  # 取最后一个时间步的预测结果

    # 功率限制处理
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for k in range(Nb):
            power[k] = math.floor(power[k] * total_power_limitation / sum(power[0:Nb]))

    # 计算干扰和容量
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    band = np.ones(37) * 500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)

    # 更新缓冲区
    for j in range(Nb):
        if (Traffic_demand[j] > Traffic_offer[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > max_buffer:
                buffer[j] = buffer[j] - max_buffer  # 缓冲数据过多，丢包
        else:
            buffer[j] = 0

    # 计算性能指标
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
    finalReturn += max(1-fitness, 0)

    # 将当前状态、动作和奖励添加到缓冲区，为下一步推理做准备
    current_action = power / power_factor
    current_reward = np.array([abs(1 - fitness)])  # 使用当前适应度的绝对值作为即时奖励
    # 计算return-to-go: 总奖励240减去已使用的步数和当前步的奖励
    steps_remaining = 240 - i - 1 - current_reward[0]
    current_return_to_go = np.array([steps_remaining])
    state_buffer.add(current_state, current_action, current_return_to_go, i)
    print('stage1_fitness:', fitness)
    pretrainedFitness.append(fitness)
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    print('-------------------')
    # time.sleep(2)

'''--------------------------------------------------画各个时刻适应度图----------------------------------------------------'''
mean_pretrainedFitness = np.mean(pretrainedFitness)
print(f"Mean of Pretrained Fitness: {mean_pretrainedFitness}")
print("final return:", finalReturn)

end_time = time.time()
time_cost = end_time - start_time
print(f"Time cost: {time_cost}")

# Plotting the line graph of untunedFitness
plt.figure(figsize=(10, 6))
# plt.plot(pretrainedFitness, label='Pretrained Fitness')
plt.scatter(range(0, len(pretrainedFitness)), pretrainedFitness, label='Pretrained Fitness')
# plt.ylim(0, 0.3)
plt.title('Pretrained Fitness')
plt.xlabel('slot')
plt.ylabel('Fitness')
plt.legend()
plt.grid(True)
plt.show()