import time

import numpy as np
from concurrent.futures import ThreadPoolExecutor
import math
import random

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
# linkbudget = 2.8741236388314805 * 10 ** (-9)
linkbudget = 8.247768733436397e-13
# power = np.ones(Nb) * 2000 / 37

BandCodes=np.ones(37)
bandBase=[]
twta_band_num=1
band_limitation= 1
total_power_limitation= 2000
single_power_limitation= 100


class DE:
    def __init__(self, dim, size, bounds, iter, F=0.5, CR=0.9):
        self.dim = dim  # 维度
        self.size = size  # 种群大小
        self.bounds = bounds  # 搜索空间边界
        self.iter = iter  # 最大迭代次数
        self.F = F  # 差分变异因子
        self.CR = CR  # 交叉概率
        self.population = np.random.uniform(bounds[0], bounds[1], (size, dim))  # 初始化种群
        self.fitness = np.full(size, float('inf'))  # 初始化适应度
        self.best_position = None  # 全局最优位置
        self.best_fitness = float('inf')  # 全局最优适应度

    def evaluate(self, fitness_func):
        for i in range(self.size):
            self.fitness[i] = fitness_func(self.population[i])
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_position = self.population[i].copy()

    def mutate(self, idx):
        candidates = list(range(self.size))
        candidates.remove(idx)
        a, b, c = random.sample(candidates, 3)
        mutant = self.population[a] + self.F * (self.population[b] - self.population[c])
        return np.clip(mutant, self.bounds[0], self.bounds[1])

    def crossover(self, target, mutant):
        trial = np.copy(target)
        for j in range(self.dim):
            if random.random() < self.CR or j == random.randint(0, self.dim - 1):
                trial[j] = mutant[j]
        return trial

    def run(self, fitness_func):
        self.evaluate(fitness_func)
        for gen in range(self.iter):
            for i in range(self.size):
                mutant = self.mutate(i)
                trial = self.crossover(self.population[i], mutant)
                trial_fitness = fitness_func(trial)
                if trial_fitness < self.fitness[i]:
                    self.population[i] = trial
                    self.fitness[i] = trial_fitness
                    if trial_fitness < self.best_fitness:
                        self.best_fitness = trial_fitness
                        self.best_position = trial.copy()
            print(f'Generation {gen + 1}: Best fitness so far: {self.best_fitness}')
        return self.best_position, self.best_fitness