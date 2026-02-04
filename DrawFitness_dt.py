import pandas as pd
import scipy
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import myutil
import random
import math
from deap import creator, base, tools, algorithms
from Pso_p import PSO
from Constants import *
from datetime import datetime
from myTransformer import DecisionTransformer
from StateBuffer import StateBuffer  # 添加StateBuffer导入

current_time = datetime.now().strftime("%Y%m%d_%H%M%S")

bandBase = []
twta_band_num = 1
band_limitation = 511
total_power_limitation = 2000
single_power_limitation = 100
BandCodes = np.ones(37)
bandInterval = 500

mat_data = scipy.io.loadmat('requests/request_240.mat')
data_matrix = mat_data['request_240']

model_name = 'model/model_dt_20251012.pth'  # 更新模型路径

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

columns = ['Index', 'Fitness']

for i in range(37):
    columns.extend([f'Buffer_{i + 1}'])
for i in range(37):
    columns.extend([f'Traffic_demand_{i + 1}'])
for i in range(37):
    columns.extend([f'Power_{i + 1}'])
df = pd.DataFrame(columns=columns)

'''--------------------------------------------------------加载模型--------------------------------------------------------'''

# 加载DecisionTransformer模型而不是原来的TransformerModel
model = DecisionTransformer(
    state_dim=37,      # 状态维度
    act_dim=37,        # 动作维度
    hidden_dim=1024,    # 隐藏层维度
    n_layer=8,         # Transformer层数
    n_head=8,          # 注意力头数
    n_inner=2048       # 前馈网络维度
)
model = torch.load(model_name, map_location=device, weights_only=False)
model = model.to(device)

print(model)

# 如果需要冻结参数或使用LoRA，可以在这里添加相关代码
# for param in model.parameters():
#     param.requires_grad = False

'''---------------------------------------------------加载请求并推理--------------------------------------------------------'''

buffer = np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
Index = 0
model_fitness_list = []
heuristic_algorithm_fitness_list = []
last_train_index = 0

# 初始化StateBuffer用于维护历史序列
state_buffer = StateBuffer(max_length=3)  # 与训练时的序列长度一致


def demo_func(x):
    beampower = np.zeros(Nb)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for i in range(Nb):
        beampower[i] = x[i]
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
                                                  interFactor=interFactor)
    band = np.ones(37) * 500
    SINR = myutil.calculateSINR(linkbudget, reInterference, beampower, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    for i in range(Nb):
        if (Traffic_demand[i] > Traffic_offer[i]):
            Pu[i] = Traffic_demand[i] - Traffic_offer[i]
        if (Traffic_demand[i] < Traffic_offer[i]):
            Po[i] = Traffic_offer[i] - Traffic_demand[i]
    USC = sum(Pu)
    OPC = sum(Po)
    fitness = (OPC + USC) / sum(Traffic_demand)
    return fitness


def eval(individual):
    for i in range(Nb):
        if individual[i] > single_power_limitation:
            individual[i] = random.uniform(0, single_power_limitation)
        if individual[i] <= 0:
            individual[i] = random.uniform(0, single_power_limitation)

    if sum(individual[0:Nb]) > total_power_limitation:
        for i in range(Nb):
            individual[i] = math.floor(individual[i] * total_power_limitation / sum(individual[0:Nb]))
    return demo_func(individual),

model.eval()
for i in range(0, data_matrix.shape[1]):
    print('i', i)
    Traffic_demand = data_matrix[:, i]
    Traffic_demand = Traffic_demand + buffer

    # 构造当前状态
    current_state = Traffic_demand / 1000  # 归一化处理

    # 如果缓冲区为空，使用零初始化历史数据
    if len(state_buffer) == 0:
        # 添加足够的初始数据
        for j in range(state_buffer.max_length):
            dummy_state = np.zeros(37)
            dummy_action = np.zeros(37)
            dummy_reward = np.zeros(1)
            state_buffer.add(dummy_state, dummy_action, dummy_reward, j)
        # 更新最后一个状态
        state_buffer.states[-1] = current_state
        state_buffer.rewards[-1] = np.array([240.0 - 0])  # 第0步，剩余240步

    # 获取历史序列数据
    states_seq, actions_seq, rewards_seq, timesteps_seq = state_buffer.get_sequence()

    # 转换为tensor并移动到设备
    states_tensor = torch.tensor(states_seq, dtype=torch.float32).unsqueeze(0).to(device)  # (1, seq_len, 37)
    actions_tensor = torch.tensor(actions_seq, dtype=torch.float32).unsqueeze(0).to(device)  # (1, seq_len, 37)
    rewards_tensor = torch.tensor(rewards_seq, dtype=torch.float32).unsqueeze(0).to(device)  # (1, seq_len, 1)
    timesteps_tensor = torch.tensor(timesteps_seq, dtype=torch.long).unsqueeze(0).to(device)  # (1, seq_len)

    # 使用DecisionTransformer模型进行推理
    with torch.no_grad():
        action_preds = model(states_tensor, actions_tensor, rewards_tensor, timesteps_tensor)
        power = action_preds[0, -1].cpu().numpy() * 100  # 取最后一个时间步的预测结果

    # 功率限制处理
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for j in range(Nb):
            power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))

    # 计算干扰和容量
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    band = np.ones(37) * 500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)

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
    model_fitness = (USC + OPC) / sum(Traffic_demand)
    print('model_fitness:', model_fitness)
    model_fitness_list.append(model_fitness)


    '''--------------------------------------推理结束，计算缓存--------------------------------------'''
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > 300:
                buffer[j] = buffer[j] - 300  # 缓冲数据过多，丢包
        else:
            buffer[j] = 0

    # 将当前状态、动作和奖励添加到缓冲区，为下一步推理做准备
    current_action = power / 100  # 逆归一化
    current_reward = np.array([abs(1 - model_fitness)])  # 使用当前适应度的绝对值作为即时奖励
    # 计算return-to-go: 总奖励240减去已使用的步数和当前步的奖励
    steps_remaining = 240 - i - 1 - current_reward[0]
    current_return_to_go = np.array([steps_remaining])
    state_buffer.add(current_state, current_action, current_return_to_go, i)

    print('-------------------')

plt.figure(figsize=(10, 6))
plt.plot(model_fitness_list, label='Model', linestyle='solid')
plt.xlabel('Slot')
plt.ylabel('MR')
plt.legend(loc='upper right')
plt.grid(True)
plt.savefig(f'./images/fitness/fitness_plot_{current_time}.png', dpi=300)
plt.show()

mean_stage1_fitness = np.mean(model_fitness_list)

file_name = f'./images/fitness/mean_fitness_{current_time}.txt'
with open(file_name, 'w') as f:
    f.write(f"Mean Stage 1 Fitness: {mean_stage1_fitness}\n")

np.savetxt('./images/fitness/lists/model_fitness_list.txt', model_fitness_list, delimiter=',')
