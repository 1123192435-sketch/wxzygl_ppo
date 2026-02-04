import numpy as np
import pandas as pd
import scipy
import torch
import matplotlib.pyplot as plt
from decision_transformer import DecisionTransformer
import myutil
import math
from Constants import *

class StateBuffer:
    def __init__(self, max_length=10):
        self.max_length = max_length
        self.states = []
        self.actions = []
        self.rewards = []
        self.timesteps = []

    def add(self, state, action, reward, timestep):
        # 确保所有输入都是一维数组
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()
        if isinstance(reward, torch.Tensor):
            reward = reward.cpu().numpy()
            
        if state.ndim > 1:
            state = state.flatten()
        if action.ndim > 1:
            action = action.flatten()
        if reward.ndim > 1:
            reward = reward.flatten()

        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.timesteps.append(timestep)

        # 保持缓冲区大小不超过最大长度
        if len(self.states) > self.max_length:
            self.states.pop(0)
            self.actions.pop(0)
            self.rewards.pop(0)
            self.timesteps.pop(0)

    def get_sequence(self):
        # 如果没有数据，返回全零序列
        if len(self.states) == 0:
            states = np.zeros((self.max_length, 37))
            actions = np.zeros((self.max_length, 37))
            rewards = np.zeros((self.max_length, 1))
            timesteps = np.zeros(self.max_length, dtype=np.int64)
            return states, actions, rewards, timesteps

        # 转换为numpy数组
        states = np.array(self.states)
        actions = np.array(self.actions)
        rewards = np.array(self.rewards)
        timesteps = np.array(self.timesteps)

        # 确保维度正确
        if states.ndim == 1:
            states = states.reshape(-1, 37)
        if actions.ndim == 1:
            actions = actions.reshape(-1, 37)
        if rewards.ndim == 1:
            rewards = rewards.reshape(-1, 1)

        # 如果序列长度不足，进行填充
        if len(states) < self.max_length:
            pad_length = self.max_length - len(states)
            # 填充到序列前面
            states = np.concatenate([np.zeros((pad_length, 37)), states], axis=0)
            actions = np.concatenate([np.zeros((pad_length, 37)), actions], axis=0)
            rewards = np.concatenate([np.zeros((pad_length, 1)), rewards], axis=0)
            timesteps = np.concatenate([np.zeros(pad_length, dtype=np.int64), timesteps])

        return states, actions, rewards, timesteps

    def __len__(self):
        return len(self.states)

# 参数设置
seq_length = 10
power_factor = 100

# 加载数据
mat_data = scipy.io.loadmat('requests/request_240.mat')
data_matrix = mat_data['request_240']
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

# 设备设置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 创建模型
model = DecisionTransformer(
    state_dim=37,      # 状态维度
    act_dim=37,        # 动作维度
    hidden_dim=128,    # 隐藏层维度
    n_layer=3,         # Transformer层数
    n_head=4,          # 注意力头数
    n_inner=256,       # 前馈网络维度
    dropout=0.1        # Dropout率
).to(device)

# 加载训练好的模型
model.load_state_dict(torch.load('model_dt_best.pth', map_location=device))
model.eval()

print("Model loaded successfully!")

# 初始化参数
buffer = np.zeros(37)
state_buffer = StateBuffer(max_length=seq_length)
fitness_list = []

# 推理循环
for i in range(data_matrix.shape[1]):
    print(f'Step {i}')
    
    # 计算当前状态（流量需求 + 缓冲区）
    traffic_demand = data_matrix[:, i] + buffer
    current_state = traffic_demand / 1000  # 归一化
    
    # 如果缓冲区为空，初始化历史数据
    if len(state_buffer) == 0:
        for j in range(seq_length):
            dummy_state = np.zeros(37)
            dummy_action = np.zeros(37)
            dummy_reward = np.array([0.0])
            state_buffer.add(dummy_state, dummy_action, dummy_reward, j)
        # 更新最后一个状态
        state_buffer.states[-1] = current_state
    
    # 获取历史序列数据
    states_seq, actions_seq, rewards_seq, timesteps_seq = state_buffer.get_sequence()
    
    # 转换为tensor并移动到设备
    states_tensor = torch.tensor(states_seq, dtype=torch.float32).unsqueeze(0).to(device)
    actions_tensor = torch.tensor(actions_seq, dtype=torch.float32).unsqueeze(0).to(device)
    rewards_tensor = torch.tensor(rewards_seq, dtype=torch.float32).unsqueeze(0).to(device)
    timesteps_tensor = torch.tensor(timesteps_seq, dtype=torch.long).unsqueeze(0).to(device)
    
    # 模型推理
    with torch.no_grad():
        action_preds = model(states_tensor, actions_tensor, rewards_tensor, timesteps_tensor)
        power = action_preds[0, -1].cpu().numpy() * power_factor  # 反归一化
    
    # 功率限制处理
    power = np.clip(power, 1, 100)  # 限制在1-100之间
    if sum(power[0:Nb]) > 2000:  # 总功率限制
        power = power * 2000 / sum(power[0:Nb])
    
    # 计算干扰和容量
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance, interFactor=interFactor)
    band = np.ones(37) * 500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    
    # 计算性能指标
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for j in range(37):
        if traffic_demand[j] > traffic_offer[j]:
            Pu[j] = traffic_demand[j] - traffic_offer[j]
        else:
            Po[j] = traffic_offer[j] - traffic_demand[j]
    
    USC = sum(Pu)
    OPC = sum(Po)
    fitness = (USC + OPC) / sum(traffic_demand)
    fitness_list.append(fitness)
    print(f'Fitness: {fitness:.6f}')
    
    # 更新缓冲区
    for j in range(Nb):
        if traffic_demand[j] > traffic_offer[j]:
            buffer[j] = traffic_demand[j] - traffic_offer[j]
            if buffer[j] > 300:  # 缓冲区上限
                buffer[j] = 300
        else:
            buffer[j] = 0
    
    # 将当前状态、动作和奖励添加到缓冲区
    current_action = power / power_factor
    current_reward = np.array([1 - fitness])  # 奖励为1-适应度
    state_buffer.add(current_state, current_action, current_reward, i)
    
    print('-------------------')

# 计算平均适应度
mean_fitness = np.mean(fitness_list)
print(f"Mean Fitness: {mean_fitness:.6f}")

# 绘制适应度曲线
plt.figure(figsize=(10, 6))
plt.plot(fitness_list)
plt.title('Decision Transformer Inference - Fitness over Time')
plt.xlabel('Time Slot')
plt.ylabel('Fitness')
plt.grid(True)
plt.show()

# 保存结果
np.savetxt('dt_new_fitness_list.txt', fitness_list, delimiter=',')