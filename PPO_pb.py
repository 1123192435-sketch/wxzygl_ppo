from numpy import *
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import math
import scipy
import xlrd
import time
import myutil
import gym
import envs
from stable_baselines3 import PPO

# Satellite segment parameter
dertaT = 30
# Satellite segment parameter
lonS = 20  # [deg] 卫星经度
latS = 0  # [deg] 卫星纬度，赤道上方
altS = 35786  # [km],卫星轨道高度GEO
f = 20  # GHz，ka工作频段
Band_tot = 500  # MHZ, 系统总的可用带宽
#  fai_b=1      # [deg] ,波宽为1°
Ant_Type = 'ITU-R S672-4 Circular'  # GEO卫星，圆形单馈源天线'ITU-R S672-4 Circular', 'ATaD_p389_n1'
# G_T = 52  # dBi，卫星天线发射功率增益
L_F = 92.45 + 20 * math.log10(altS * f)  # dB 自由空间传输损耗----值约209.54
# Ground segment parameter
R = 6400  # Km 地球半径
G_R = 41.7  # dB , 地面终端接收天线增益
Pth = -110  # dBm ,终端的功率阈值
radius = 350  # [km],beam radius
# color = 4  # 多波束频率复用因子
C2N_Max = 15  # dB
OBO = 5
# LinkGain = G_T + G_R - L_F  # 单位：dB，卫星链路的功率增益系数
NB = 1.412537545 * 1e-12  # dBW 噪声功率
N0 = 4.14 * 1e-21  # 功率谱密度
Ptot = 1700  # w卫星总功率
limitP = 100  # 单波束功率限制
Nb = 37  # 卫星波束数量
linkbudget = 8.247768733436397e-13

# starttime = time.time()
bandBase=[1]
twta_band_num=3
band_limitation= 7
total_power_limitation= 2000
single_power_limitation= 100
bandInterval=125

mat_data = scipy.io.loadmat('requests/request.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request']  # 替换为您在MAT文件中的变量名

beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)


env=envs.BandPowerAllocationEnv()

# 创建PPO agent
# model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0005, n_steps=1024, batch_size=32, n_epochs=5, gamma=0.98, gae_lambda=0.9, clip_range=0.1)


# 加载模型
model = PPO.load("ppo_band_power_allocation")
model.set_env(env)
# model.learn(total_timesteps=10000000)

# # 保存模型
model.save("ppo_band_power_allocation")



# 测试模型
observation = env.reset()
buffer=np.zeros(Nb)

def DrawDemandAndOffer(Traffic_demand, Traffic_offer):
    index = np.arange(Nb)
    fig = plt.figure(figsize=(12, 9))  # 画出各波束的容量图
    bar_width = 0.3
    ax = fig.add_subplot(111)
    bar_width = 0.3
    ax.set_xlim(-0.3, Nb + 0.3)
    plt.bar(index, Traffic_demand, bar_width, color='y', label='Traffic_demand')
    plt.bar(index + 0.3, Traffic_offer, bar_width, color='b', label='Traffic_offer', hatch='//')
    plt.xlabel('beam', fontsize=16)
    plt.ylabel('Capacity', fontsize=16)
    plt.legend(loc=0)
    plt.show()


for i in range(10):
    Traffic_demand = 2 * data_matrix[:, i% 240]
    action, _states = model.predict(observation)
    observation, reward, done, info = env.step(action)
    print('reward:', reward)
    # print('action:', action)
    # print('observation:', observation)
    # BandCodes, power = np.split(action, 2)
    band_binary = np.round(action[:37*twta_band_num])
    power = action[37 * twta_band_num:]
    reshaped_band_binary = band_binary.reshape(-1, twta_band_num)
    BandCodes = []
    for i in range(37):
        BandCodes.append(myutil.toDecimal(reshaped_band_binary[i]))
    # 将带宽分配的动作乘以7并取整数
    # BandCodes = np.round(BandCodes * 7).astype(int)
    print('BandCodes:', BandCodes)
    # 将功率分配的动作乘以100
    power = power * 100
    if sum(power) > total_power_limitation:
        for i in range(37):
            power[i] = power[i] * total_power_limitation / sum(power)
    print('power:', power)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)

    interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
                                              bandBase=bandBase)
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase,
                          bandInterval=bandInterval)
    SINRx = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINRx, band) / (10 ** 6)
    Traffic_demand = Traffic_demand + buffer
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            Pu[j] = Traffic_demand[j] - Traffic_offer[j]
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > 500:
                buffer[j] = buffer[j] - 500  # 缓冲数据过多，丢包
        else:
            Po[j] = Traffic_offer[j] - Traffic_demand[j]
            buffer[j] = 0
    USC = sum(Pu)
    OPC = sum(Po)
    DrawDemandAndOffer(Traffic_demand, Traffic_offer)
