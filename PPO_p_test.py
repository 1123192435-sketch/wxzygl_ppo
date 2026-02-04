import numpy as np
import matplotlib.pyplot as plt
import scipy.io
import time
from stable_baselines3.common.env_checker import check_env
import myutil
from stable_baselines3 import PPO
import pandas as pd
from envs import TestPowerAllocationEnv


#能用、效果还可以的DRL，240个step的平均总reward能达到217

# 环境参数
Nb = 37  # 波束数量
single_power_limitation = 100
total_power_limitation = 2000
bandBase = []
twta_band_num = 1
bandInterval = 500
linkbudget = 8.247768733436397e-13
N0 = 4.14 * 1e-21  # 噪声功率谱密度


# 配置 TensorBoard 日志路径
tensorboard_log_dir = "./tensorboard_logs/"


# 加载请求数据
mat_data = scipy.io.loadmat('requests/request_240.mat')
test_data_matrix = mat_data['request_240']
data_matrix = test_data_matrix.T

# df = pd.read_csv('data/dataset_p_train.csv')
# data_matrix = df.loc[:,'Traffic_demand_1':'Traffic_demand_37'].values


# 波束位置计算
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

# 创建环境
env = TestPowerAllocationEnv()
check_env(env)

# # 创建 PPO 智能体
# policy_kwargs = dict(
#     net_arch=[dict(pi=[512, 256, 256], vf=[512, 256, 256])],
#     activation_fn=torch.nn.Tanh
# )
# # === 训练 PPO 智能体 ===
# model = PPO("MlpPolicy", env, verbose=1,
#             learning_rate=2e-5, n_steps=1024, batch_size=128,
#             n_epochs=10, gamma=0.05, gae_lambda=0.95, clip_range=0.2
#             , policy_kwargs=policy_kwargs,ent_coef=0.01,tensorboard_log=tensorboard_log_dir)


# # 加载模型
# model = PPO.load("./RLmodels/ppo_power_allocation_0520")
# model.set_env(env)
#
#
# # 定期保存模型的回调
# checkpoint_callback = CheckpointCallback(save_freq=100000, save_path="./RLmodels/", name_prefix="ppo_power_allocation_0520")
#
#
# # 将回调函数组合
# callback = CallbackList([checkpoint_callback])
#
# # 自定义日志记录器
# new_logger = configure(tensorboard_log_dir, ["stdout", "tensorboard"])
# model.set_logger(new_logger)
#
# # 训练模型
# model.learn(total_timesteps=2000000 , callback=callback)
# # 保存模型
# model.save("./RLmodels/ppo_power_allocation_0520")

# === 测试已训练的智能体 ===
# 加载模型
model = PPO.load("./RLmodels/best/ppo_power_allocation_0521")
model.set_env(env)

# 初始化环境
observation, _ = env.reset()
buffer = np.zeros(Nb)


def DrawDemandAndOffer(Traffic_demand, Traffic_offer):
    """绘制每个波束的容量供需图"""
    index = np.arange(Nb)
    plt.figure(figsize=(12, 6))
    plt.bar(index, Traffic_demand, width=0.3, color='orange', label='Traffic Demand')
    plt.bar(index + 0.3, Traffic_offer, width=0.3, color='blue', label='Traffic Offer')
    plt.xlabel("Beam Index")
    plt.ylabel("Capacity (Mbps)")
    plt.legend()
    plt.title("Beam Traffic Demand vs Offer")
    plt.grid(True)
    plt.show()



# first_demand = data_matrix[0, :]
# 将第一个时隙的需求数据转换为环境的观察空间
# observation = np.concatenate((first_demand, np.zeros(Nb*3 +1, dtype=np.float32)))
fitnessList = []

for i in range(240):
    Traffic_demand =  data_matrix[i, :]

    # 使用训练好的模型预测动作
    action, _ = model.predict(observation)
    observation, reward, terminated, truncated, _ = env.step(action)
    print(f"Time step {i}, Reward: {reward:.4f}")

    # 提取功率动作
    power = np.array(action+1)/2*single_power_limitation
    if power.sum() > total_power_limitation:
        power = power * total_power_limitation / power.sum()

    BandCodes = np.ones(Nb)  # 固定频带编码

    # 计算链路性能
    interFactor = myutil.calculateInterFactor(Nb, BandCodes, twta_band_num, bandBase)
    reInterference = myutil.calculateInterference(Nb, power, distance, interFactor)
    band = myutil.getBand(BandCodes, twta_band_num, bandBase, bandInterval)
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / 1e6  # 单位转为 Mbps

    total_demand = observation[0:37]*1000
    # 缓存和丢包处理
    Pu, Po = np.zeros(Nb), np.zeros(Nb)
    Traffic_demand += buffer
    for j in range(Nb):
        if Traffic_demand[j] > Traffic_offer[j]:
            Pu[j] = Traffic_demand[j] - Traffic_offer[j]
            buffer[j] = Pu[j]
            if buffer[j] > 300:
                buffer[j] = 300  # 超过限制丢包
        else:
            Po[j] = Traffic_offer[j] - Traffic_demand[j]
            buffer[j] = 0

    USC = Pu.sum()
    OPC = Po.sum()
    fitness = (USC + OPC) / sum(total_demand)
    fitnessList.append(fitness)
    print('fitness:', fitness)
    # print(f"Unserved: {USC:.2f}, Overserved: {OPC:.2f}")

    # 绘图展示每时隙容量匹配情况
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)

    # 可选延时查看效果
    # time.sleep(1)

mean_fitness = np.mean(fitnessList)
print(f"Mean of Pretrained Fitness: {mean_fitness}")

np.savetxt('./images/fitness/lists/DRLfitnessList.txt', fitnessList, delimiter=',')


plt.figure(figsize=(10, 6))
plt.plot(fitnessList, label='DRL', linestyle='solid')
plt.xlabel('Slot')
plt.ylabel('MR')
plt.legend(loc='upper right')
plt.grid(True)
plt.show()