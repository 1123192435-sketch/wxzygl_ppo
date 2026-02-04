import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import myutil
import scipy.io


# 卫星与系统参数
Nb = 37  # 波束数量
total_power_limitation = 2000
single_power_limitation = 100
linkbudget = 8.247768733436397e-13
N0 = 4.14 * 1e-21
max_buffer = 0
bandInterval =500
curBand =500

# 加载请求数据
# mat_data = scipy.io.loadmat('requests/request_240.mat')
# data_matrix = mat_data['request_240']
df = pd.read_csv('data/dataset_p_train.csv')
data_matrix = df.loc[:,'Traffic_demand_1':'Traffic_demand_37'].values
# print(data_matrix.shape)

#测试数据
mat_data = scipy.io.loadmat('requests/request_240_1_0.5.mat')
test_data_matrix = mat_data['request_240_1_0.5']
test_data_matrix = test_data_matrix.T

# 波束位置信息和距离矩阵
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)

interFactor = np.ones((Nb, Nb))
band = np.ones(37) * 500

class PowerAllocationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(Nb,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=np.finfo(np.float32).max, shape=(Nb *4 +1 ,), dtype=np.float32)
        # 观察空间分三部分，第一部分为下一时刻的需求，第二部分为本时刻的动作，第三部分为本时刻提供的容量
        self.BandCodes = np.ones(Nb)
        self.twta_band_num = 1
        self.bandBase = []
        self.bandInterval = 500
        self.iteration = 0

        self.observation = np.zeros(Nb *4 +1, dtype=np.float32)
        self.buffer = np.zeros(Nb, dtype=np.float32)
        self.demand = np.zeros(Nb, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.iteration = 0
        self.buffer = np.zeros(Nb)
        self.demand = data_matrix[0, :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((total_demand, np.zeros(Nb*3 +1, dtype=np.float32)))
        return self.observation, {}

    def step(self, action):
        # action = np.clip(action, 0, 1)*single_power_limitation
        cur_action = action.copy()
        action = np.array(action+1)/2*single_power_limitation
        terminated = False
        truncated = False
        power_penalty = 0
        if np.sum(action) > total_power_limitation:
            action = action * total_power_limitation / np.sum(action)
            power_penalty = np.sum(action)/total_power_limitation

        # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=self.BandCodes,
        #                                           twta_band_num=self.twta_band_num, bandBase=self.bandBase)
        # interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=action,
                                                       beamDistance=distance, interFactor=interFactor)
        # band = myutil.getBand(self.BandCodes, twta_band_num=self.twta_band_num,
        #                       bandBase=self.bandBase, bandInterval=self.bandInterval)
        # band = np.ones(37) * 500
        SINR = myutil.calculateSINR(linkbudget, reInterference, action, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / 1e6

        Traffic_demand = self.demand + self.buffer
        Pu = np.maximum(Traffic_demand - Traffic_offer, 0)
        Po = np.maximum(Traffic_offer - Traffic_demand, 0)
        USC = sum(Pu)
        OPC = sum(Po)
        diff = USC + OPC
        SI = Traffic_offer / Traffic_demand

        self.buffer = Pu
        # reward = max(0.0,  1 - diff / np.sum(Traffic_demand))
        reward = 1 - diff / np.sum(Traffic_demand) - power_penalty

        # 丢包惩罚（缓冲太多）
        dropped = np.where(self.buffer > max_buffer)[0]
        if len(dropped) > 0:
            total_dropped = np.sum(self.buffer[dropped] - max_buffer)  # 丢弃量 = 超出部分
            self.buffer[dropped] = max_buffer  # 强制设置最大缓冲为 300
            # reward -= 0.001 * total_dropped  # 惩罚与丢弃量成比例

        # 时间更新
        self.iteration += 1
        terminated =  bool(self.iteration >= 240)
        # truncated = bool(np.mean(self.buffer) >= 300)

        self.demand =  data_matrix[self.iteration%240, :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((
            total_demand,
            (self.buffer / 1000).astype(np.float32),
            cur_action,
            SI ,
            np.array([self.iteration / data_matrix.shape[0]], dtype=np.float32)
        )).astype(np.float32)
        return self.observation, reward, terminated, truncated, {}


class PowerBand500AllocationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(Nb,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=np.finfo(np.float32).max, shape=(Nb *4 +1 ,), dtype=np.float32)
        # 观察空间分三部分，第一部分为下一时刻的需求，第二部分为本时刻的动作，第三部分为本时刻提供的容量
        self.BandCodes = np.ones(Nb)
        self.twta_band_num = 1
        self.bandBase = []
        self.bandInterval = 500
        self.iteration = 0
        self.max_buffer = 0
        self.observation = np.zeros(Nb *4 +1, dtype=np.float32)
        self.buffer = np.zeros(Nb, dtype=np.float32)
        self.demand = np.zeros(Nb, dtype=np.float32)
        self.mat_data = scipy.io.loadmat('requests/request_240.mat')
        self.data_matrix = self.mat_data['request_240']

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.iteration = 0
        self.buffer = np.zeros(Nb)
        self.demand = self.data_matrix[:, 0]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((total_demand, np.zeros(Nb*3 +1, dtype=np.float32)))
        return self.observation, {}

    def step(self, action):
        # action = np.clip(action, 0, 1)*single_power_limitation
        cur_action = action.copy()
        action = np.array(action+1)/2*single_power_limitation
        terminated = False
        truncated = False
        power_penalty = 0
        if np.sum(action) > total_power_limitation:
            action = action * total_power_limitation / np.sum(action)
            power_penalty = np.sum(action)/total_power_limitation

        # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=self.BandCodes,
        #                                           twta_band_num=self.twta_band_num, bandBase=self.bandBase)
        # interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=action,
                                                       beamDistance=distance, interFactor=interFactor)
        # band = myutil.getBand(self.BandCodes, twta_band_num=self.twta_band_num,
        #                       bandBase=self.bandBase, bandInterval=self.bandInterval)
        band = np.ones(37) * self.bandInterval
        SINR = myutil.calculateSINR(linkbudget, reInterference, action, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / 1e6

        Traffic_demand = self.demand + self.buffer
        Pu = np.maximum(Traffic_demand - Traffic_offer, 0)
        Po = np.maximum(Traffic_offer - Traffic_demand, 0)
        USC = sum(Pu)
        OPC = sum(Po)
        diff = USC + OPC
        SI = Traffic_offer / Traffic_demand

        self.buffer = Pu
        # reward = max(0.0,  1 - diff / np.sum(Traffic_demand))
        reward = 1 - diff / np.sum(Traffic_demand) - power_penalty

        # 丢包惩罚（缓冲太多）
        dropped = np.where(self.buffer > self.max_buffer)[0]
        if len(dropped) > 0:
            total_dropped = np.sum(self.buffer[dropped] - self.max_buffer)  # 丢弃量 = 超出部分
            self.buffer[dropped] = self.max_buffer  # 强制设置最大缓冲为 300
            # reward -= 0.001 * total_dropped  # 惩罚与丢弃量成比例

        # 时间更新
        self.iteration += 1
        terminated =  bool(self.iteration >= 240)
        # truncated = bool(np.mean(self.buffer) >= 300)

        self.demand =  self.data_matrix[:, self.iteration%240]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((
            total_demand,
            (self.buffer / 1000).astype(np.float32),
            cur_action,
            SI ,
            np.array([self.iteration / data_matrix.shape[0]], dtype=np.float32)
        )).astype(np.float32)
        return self.observation, reward, terminated, truncated, {}


class PowerBand700AllocationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(Nb,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=np.finfo(np.float32).max, shape=(Nb *4 +1 ,), dtype=np.float32)
        # 观察空间分三部分，第一部分为下一时刻的需求，第二部分为本时刻的动作，第三部分为本时刻提供的容量
        self.BandCodes = np.ones(Nb)
        self.twta_band_num = 1
        self.bandBase = []
        self.bandInterval = 700
        self.iteration = 0
        self.max_buffer = 0
        self.observation = np.zeros(Nb *4 +1, dtype=np.float32)
        self.buffer = np.zeros(Nb, dtype=np.float32)
        self.demand = np.zeros(Nb, dtype=np.float32)
        self.mat_data = scipy.io.loadmat('requests/request_240.mat')
        self.data_matrix = self.mat_data['request_240']

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.iteration = 0
        self.buffer = np.zeros(Nb)
        self.demand = self.data_matrix[:, 0]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((total_demand, np.zeros(Nb*3 +1, dtype=np.float32)))
        return self.observation, {}

    def step(self, action):
        # action = np.clip(action, 0, 1)*single_power_limitation
        cur_action = action.copy()
        action = np.array(action+1)/2*single_power_limitation
        terminated = False
        truncated = False
        power_penalty = 0
        if np.sum(action) > total_power_limitation:
            action = action * total_power_limitation / np.sum(action)
            power_penalty = np.sum(action)/total_power_limitation

        # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=self.BandCodes,
        #                                           twta_band_num=self.twta_band_num, bandBase=self.bandBase)
        # interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=action,
                                                       beamDistance=distance, interFactor=interFactor)
        # band = myutil.getBand(self.BandCodes, twta_band_num=self.twta_band_num,
        #                       bandBase=self.bandBase, bandInterval=self.bandInterval)
        band = np.ones(37) * self.bandInterval
        SINR = myutil.calculateSINR(linkbudget, reInterference, action, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / 1e6

        Traffic_demand = self.demand + self.buffer
        Pu = np.maximum(Traffic_demand - Traffic_offer, 0)
        Po = np.maximum(Traffic_offer - Traffic_demand, 0)
        USC = sum(Pu)
        OPC = sum(Po)
        diff = USC + OPC
        SI = Traffic_offer / Traffic_demand

        self.buffer = Pu
        # reward = max(0.0,  1 - diff / np.sum(Traffic_demand))
        reward = 1 - diff / np.sum(Traffic_demand) - power_penalty

        # 丢包惩罚（缓冲太多）
        dropped = np.where(self.buffer > self.max_buffer)[0]
        if len(dropped) > 0:
            total_dropped = np.sum(self.buffer[dropped] - self.max_buffer)  # 丢弃量 = 超出部分
            self.buffer[dropped] = self.max_buffer  # 强制设置最大缓冲为 300
            # reward -= 0.001 * total_dropped  # 惩罚与丢弃量成比例

        # 时间更新
        self.iteration += 1
        terminated =  bool(self.iteration >= 240)
        # truncated = bool(np.mean(self.buffer) >= 300)

        self.demand =  self.data_matrix[:, self.iteration%240]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((
            total_demand,
            (self.buffer / 1000).astype(np.float32),
            cur_action,
            SI ,
            np.array([self.iteration / data_matrix.shape[0]], dtype=np.float32)
        )).astype(np.float32)
        return self.observation, reward, terminated, truncated, {}

class TestPowerAllocationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(Nb,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=np.finfo(np.float32).max, shape=(Nb *4 +1 ,), dtype=np.float32)
        # 观察空间分三部分，第一部分为下一时刻的需求，第二部分为本时刻的动作，第三部分为本时刻提供的容量
        self.BandCodes = np.ones(Nb)
        self.twta_band_num = 1
        self.bandBase = []
        self.bandInterval = 500
        self.iteration = 0

        self.observation = np.zeros(Nb *4 +1, dtype=np.float32)
        self.buffer = np.zeros(Nb, dtype=np.float32)
        self.demand = np.zeros(Nb, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.iteration = 0
        self.buffer = np.zeros(Nb)
        self.demand = test_data_matrix[0, :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((total_demand, np.zeros(Nb*3 +1, dtype=np.float32)))
        return self.observation, {}

    def step(self, action):
        # action = np.clip(action, 0, 1)*single_power_limitation
        cur_action = action.copy()
        action = np.array(action+1)/2*single_power_limitation
        terminated = False
        truncated = False
        power_penalty = 0
        if np.sum(action) > total_power_limitation:
            action = action * total_power_limitation / np.sum(action)
            power_penalty = np.sum(action)/total_power_limitation

        # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=self.BandCodes,
        #                                           twta_band_num=self.twta_band_num, bandBase=self.bandBase)
        # interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=action,
                                                       beamDistance=distance, interFactor=interFactor)
        # band = myutil.getBand(self.BandCodes, twta_band_num=self.twta_band_num,
        #                       bandBase=self.bandBase, bandInterval=self.bandInterval)
        # band = np.ones(37) * 500
        SINR = myutil.calculateSINR(linkbudget, reInterference, action, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / 1e6

        Traffic_demand = self.demand + self.buffer
        Pu = np.maximum(Traffic_demand - Traffic_offer, 0)
        Po = np.maximum(Traffic_offer - Traffic_demand, 0)
        USC = sum(Pu)
        OPC = sum(Po)
        diff = USC + OPC
        SI = Traffic_offer / Traffic_demand

        self.buffer = Pu
        # reward = max(0.0,  1 - diff / np.sum(Traffic_demand))
        reward = 1 - diff / np.sum(Traffic_demand) - power_penalty

        # 丢包惩罚（缓冲太多）
        dropped = np.where(self.buffer > 300)[0]
        if len(dropped) > 0:
            total_dropped = np.sum(self.buffer[dropped] - 300)  # 丢弃量 = 超出部分
            self.buffer[dropped] = 300  # 强制设置最大缓冲为 300
            # reward -= 0.001 * total_dropped  # 惩罚与丢弃量成比例

        # 时间更新
        self.iteration += 1
        terminated =  bool(self.iteration >= 240)
        # truncated = bool(np.mean(self.buffer) >= 300)

        self.demand =  test_data_matrix[self.iteration%240, :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((
            total_demand,
            (self.buffer / 1000).astype(np.float32),
            cur_action,
            SI ,
            np.array([self.iteration / 960], dtype=np.float32)
        )).astype(np.float32)
        return self.observation, reward, terminated, truncated, {}

class WYPowerAllocationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-2.0, high=2.0, shape=(Nb,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.finfo(np.float32).max, high=np.finfo(np.float32).max, shape=(Nb *3 ,), dtype=np.float32)
        # 观察空间分三部分，第一部分为下一时刻的需求，第二部分为本时刻的动作，第三部分为本时刻提供的容量
        self.BandCodes = np.ones(Nb)
        self.twta_band_num = 1
        self.bandBase = []
        self.bandInterval = 500
        self.iteration = 0

        self.observation = np.zeros(Nb *3, dtype=np.float32)
        self.buffer = np.zeros(Nb, dtype=np.float32)
        self.demand = np.zeros(Nb, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.iteration = 0
        self.buffer = np.zeros(Nb)
        self.demand = data_matrix[0, :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((total_demand, np.zeros(Nb*2, dtype=np.float32)))
        return self.observation, {}

    def step(self, action):
        # action = np.clip(action, 0, 1)*single_power_limitation
        cur_action = action.copy()
        action = np.array(10**(action))
        terminated = False
        truncated = False

        power_penalty = 0
        if np.sum(action) > total_power_limitation:
            action = action * total_power_limitation / np.sum(action)
            power_penalty = np.sum(action) / total_power_limitation

        # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=self.BandCodes,
        #                                           twta_band_num=self.twta_band_num, bandBase=self.bandBase)
        # interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=action,
                                                       beamDistance=distance, interFactor=interFactor)
        # band = myutil.getBand(self.BandCodes, twta_band_num=self.twta_band_num,
        #                       bandBase=self.bandBase, bandInterval=self.bandInterval)
        # band = np.ones(37) * 500
        SINR = myutil.calculateSINR(linkbudget, reInterference, action, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / 1e6
        Traffic_demand = self.demand + self.buffer

        SI, SI_ave, JI, Unmet_Capacity, Excess_Capacity, delta = SatisAndJustIndicator_SGM(Traffic_demand, Traffic_offer)
        belta = sum(Traffic_offer) / len(Traffic_offer)
        SGM = perturbate_feasible_Point(SI, delta, belta)

        Pu = np.maximum(Traffic_demand - Traffic_offer, 0)
        Po = np.maximum(Traffic_offer - Traffic_demand, 0)

        USC = sum(Pu)
        OPC = sum(Po)
        diff = USC + OPC
        # SGM = 1 - np.mean(np.abs(1-np.exp(-theta_u))**3) - np.mean(np.abs(1-np.exp(-theta_o))**3)

        self.buffer = Pu
        reward = SGM - power_penalty

        # 丢包惩罚（缓冲太多）
        dropped = np.where(self.buffer > 300)[0]
        if len(dropped) > 0:
            total_dropped = np.sum(self.buffer[dropped] - 300)  # 丢弃量 = 超出部分
            self.buffer[dropped] = 300  # 强制设置最大缓冲为 300
            # reward -= 0.001 * total_dropped  # 惩罚与丢弃量成比例

        # 时间更新
        self.iteration += 1
        terminated =  bool(self.iteration >= 240)
        # truncated = bool(np.mean(self.buffer) >= 300)

        self.demand =  data_matrix[self.iteration%240, :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((
            total_demand,
            # (self.buffer / 1000).astype(np.float32),
            cur_action,
            SI,
        )).astype(np.float32)

        info = {
            "mean_SI": np.mean(SI)
        }

        return self.observation, reward, terminated, truncated, info

def perturbate_feasible_Point(SI, delta, belta):
    Nb = 37
    C = []  # C=SI+j*delta
    C_fix = []
    C_reshape = []
    num_0 = 0  # 记录SI为0的数量
    for i in range(Nb):
        if SI[i] != 0:
            C.append(complex(SI[i], delta[i]))
        else:
            num_0 = num_0 + 1

    for i in range(len(C)):
        if C[i].real <= 1:
            # if C[i].real == 0 or C[i].real == 'nan':
            #     num_0 = num_0+1
            # C_fix.append(0)
            # else:
            temp_real = 1 - 1 / (C[i].real * 0.97)
            temp_imag = C[i].imag / belta
            C_fix.append(complex(temp_real, temp_imag))

        elif C[i].real > 1:
            temp_real = C[i].real - 1
            temp_imag = C[i].imag / belta
            C_fix.append(complex(temp_real, temp_imag))
    # print('C_fix.length:',len(C_fix))
    # print('C_fix:', C_fix)
    # print('num_0:', num_0)
    for i in range(len(C_fix)):
        C_reshape.append(1 - np.exp(-np.abs(C_fix[i])))  # 1-e的-|C_fix[i]|次方
    Sum = 0
    for i in range(len(C_reshape)):
        Sum += pow(C_reshape[i], 3)
    SGM = 1 - Sum / Nb - 0.1 * num_0  # 若某个小区分配带宽为0，则增加惩罚项
    return SGM


def SatisAndJustIndicator_SGM(Traffic_request, Traffic_offer):
    SI = np.zeros(len(Traffic_request))
    delta = np.zeros(len(Traffic_request))
    S = 0
    Unmet_Capacity = 0
    Excess_Capacity = 0
    for i in range(len(Traffic_offer)):
        SI[i] = Traffic_offer[i] / Traffic_request[i]
        delta[i] = Traffic_offer[i] - Traffic_request[i]
        S = S + min(SI[i], 1) ** 2
        if (Traffic_request[i] > Traffic_offer[i]):
            Unmet_Capacity = Unmet_Capacity + (Traffic_request[i] - Traffic_offer[i])
        if (Traffic_request[i] < Traffic_offer[i]):
            Excess_Capacity = Excess_Capacity + (Traffic_offer[i] - Traffic_request[i])
    JI_Unmet_array = SI[np.where(np.array(SI) <= 1)]
    JI_Unmet_list = list(JI_Unmet_array)
    JI = (sum(JI_Unmet_list)) ** 2 / (len(Traffic_request) * S)
    SI_ave = sum(SI) / len(Traffic_request)  # 求平均SI
    return SI, SI_ave, JI, Unmet_Capacity, Excess_Capacity, delta  # JI：满意度




class PowerAllocationDiscreteEnv(gym.Env):
    metadata = {"render_modes": []}
    #离散动作空间的环境，效果极差

    def __init__(self):
        super().__init__()
        self.action_space = spaces.MultiDiscrete([1001] * Nb)
        self.observation_space = spaces.Box(low=-1.0, high=np.finfo(np.float32).max, shape=(Nb *3 ,), dtype=np.float32)
        # 观察空间分三部分，第一部分为下一时刻的需求，第二部分为本时刻的动作，第三部分为本时刻提供的容量
        self.BandCodes = np.ones(Nb)
        self.twta_band_num = 1
        self.bandBase = []
        self.bandInterval = 500
        self.iteration = 0

        self.observation = np.zeros(Nb *3, dtype=np.float32)
        self.buffer = np.zeros(Nb, dtype=np.float32)
        self.demand = np.zeros(Nb, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.iteration = 0
        self.buffer = np.zeros(Nb)
        self.demand = data_matrix[0, :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((total_demand, np.zeros(Nb*2, dtype=np.float32)))
        return self.observation, {}

    def step(self, action):
        # action = np.clip(action, 0, 1)*single_power_limitation
        reward = 1
        cur_action = action.copy()
        action = np.array(action)/10
        terminated = False
        truncated = False

        if np.sum(action) > total_power_limitation:
            action = action * total_power_limitation / np.sum(action)
            reward = reward - (np.sum(action)/total_power_limitation - 1)

        # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=self.BandCodes,
        #                                           twta_band_num=self.twta_band_num, bandBase=self.bandBase)
        # interFactor = np.ones((Nb, Nb))
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=action,
                                                       beamDistance=distance, interFactor=interFactor)
        # band = myutil.getBand(self.BandCodes, twta_band_num=self.twta_band_num,
        #                       bandBase=self.bandBase, bandInterval=self.bandInterval)
        # band = np.ones(37) * 500
        SINR = myutil.calculateSINR(linkbudget, reInterference, action, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / 1e6

        Traffic_demand = self.demand + self.buffer
        Pu = np.maximum(Traffic_demand - Traffic_offer, 0)
        Po = np.maximum(Traffic_offer - Traffic_demand, 0)
        USC = sum(Pu)
        OPC = sum(Po)
        diff = USC + OPC

        self.buffer = Pu
        reward = reward - diff / np.sum(Traffic_demand)

        # 丢包惩罚（缓冲太多）
        dropped = np.where(self.buffer > 300)[0]
        if len(dropped) > 0:
            total_dropped = np.sum(self.buffer[dropped] - 300)  # 丢弃量 = 超出部分
            self.buffer[dropped] = 300  # 强制设置最大缓冲为 300
            # reward -= 0.001 * total_dropped  # 惩罚与丢弃量成比例

        # 时间更新
        self.iteration += 1
        terminated =  bool(self.iteration >= data_matrix.shape[0])
        # truncated = bool(np.mean(self.buffer) >= 300)

        self.demand =  data_matrix[self.iteration%data_matrix.shape[0], :]
        total_demand = ((self.demand + self.buffer) / 1000).astype(np.float32)
        self.observation = np.concatenate((total_demand, cur_action/1000, Traffic_offer/1000)).astype(np.float32)

        return self.observation, reward, terminated, truncated, {}

    def render(self):
        pass  # 可选：实现可视化

    def close(self):
        pass
