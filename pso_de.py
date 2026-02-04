from collections import deque
from filecmp import cmp
import functools
from numpy import *
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import math
import itur
import gym
import scipy
import xlrd
from gym import spaces, core
import time
import util

# 含有粒子群和差分进化 适应度为USC+OPC bandbase=[1,1,1,1]

starttime = time.time()
dertaT = 30
# Satellite segment parameter
lonS = 20  # [deg] 卫星经度
latS = 0  # [deg] 卫星纬度，赤道上方
altS = 35786  # [km],卫星轨道高度GEO
f = 20  # GHz，ka工作频段
Band_tot = 500  # MHZ, 系统总的可用带宽
#  fai_b=1      # [deg] ,波宽为1°
Ant_Type = 'ITU-R S672-4 Circular'  # GEO卫星，圆形单馈源天线'ITU-R S672-4 Circular', 'ATaD_p389_n1'
G_T = 52  # dBi，卫星天线发射功率增益
L_F = 92.45 + 20 * math.log10(altS * f)  # dB 自由空间传输损耗----值约209.54
# Ground segment parameter
R = 6400  # Km 地球半径
G_R = 41.7  # dB , 地面终端接收天线增益
Pth = -110  # dBm ,终端的功率阈值
radius = 350  # [km],beam radius
color = 4  # 多波束频率复用因子
C2N_Max = 15  # dB
OBO = 5
LinkGain = G_T + G_R - L_F  # 单位：dB，卫星链路的功率增益系数
NB = 1.412537545 * 1e-12  # dBW 噪声功率
N0 = 4.14 * 1e-21  # 功率谱密度
Ptot = 1700  # w卫星总功率
limitP = 100  # 单波束功率限制
Nb = 37  # 卫星波束数量
linkbudget = 2.8741236388314805 * 10 ** (-9)


class Individual():  # 个体
    def __init__(self, Traffic_demand, bandCodes, Traffic_offer, name, generation):

        self.satisVec = []  # offer/demand
        self.Pu = np.zeros(Nb)
        self.Po = np.zeros(Nb)
        self.USC = 0  # 未满足的系统容量
        self.OPC = 0
        self.fitness = 0
        self.SI = 0
        self.name = name
        self.velocity = np.zeros(Nb)
        self.position = bandCodes  # 速度和位置放在Individual
        self.p_best = bandCodes  # 历史最优
        self.Traffic_demand = Traffic_demand
        self.bandCodes = bandCodes
        self.best_USC = 0
        self.all_band = 0
        self.Traffic_offer = Traffic_offer
        # self.linkbudget=linkbudget
        # self.freelinkloss=freelinkloss
        self.generation = generation
        self.SatisAndJustIndicator()

        self.dominations = set()
        self.bedominatedcount = 0
        self.rank = 0
        self.distance = 0

    """
    个体对环境的适应度
    """

    def get_fitness(self):
        return self.fitness

    # 个体当前参数的更新，功率 或者 带宽
    def update(self, traffic_offer):
        self.Traffic_offer = traffic_offer
        self.SatisAndJustIndicator()

    # 各个指标的计算
    def SatisAndJustIndicator(self):
        self.satisVec.clear()
        self.SI = sum(self.Traffic_offer) / sum(self.Traffic_demand)  # 总供给/总需求
        self.all_band = util.getBand(self.position, 10, None, 50)
        s = 0
        # 单波束供给/单波束需求  矩阵
        UnsatisCapacity = 0  # 供不应求
        OverProvCapacity = 0  # 供大于求
        for i in range(len(self.Traffic_offer)):  # ?
            self.satisVec.append((self.Traffic_offer[i] / self.Traffic_demand[i]))
            s = s + (self.Traffic_offer[i] / self.Traffic_demand[i]) ** 2

            if (self.Traffic_demand[i] > self.Traffic_offer[i]):
                # UnsatisCapacity = UnsatisCapacity + (Traffic_demand[i] - Traffic_offer[i])
                self.Pu[i] = self.Traffic_demand[i] - self.Traffic_offer[i]

            if (self.Traffic_demand[i] < self.Traffic_offer[i]):
                # OverProvCapacity = OverProvCapacity + (Traffic_offer[i] - Traffic_demand[i])
                self.Po[i] = self.Traffic_offer[i] - self.Traffic_demand[i]
        self.JI = sum(self.satisVec) ** 2 / (len(self.Traffic_demand) * s)
        UnsatisCapacity = sum(self.Pu)
        OverProvCapacity = sum(self.Po)
        self.USC = UnsatisCapacity
        self.OPC = OverProvCapacity
        self.fitness = self.USC + self.OPC


class Pso():
    def __init__(self, w, c1, c2, F, CR, Traffic_demand, initsize, reDistance, M):
        self.population = {}  # 种群，是一个哈希表，“名称”-“个体”映射
        self.avg_band = None
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.power = np.ones(Nb) * (2000 / 37)
        # self.velocity=np.zeros((initsize,Nb))
        # self.position=np.zeros((initsize,Nb))
        self.reDistance = reDistance
        self.g_best = np.zeros(Nb)  # 最优个体
        self.g_bestfitness = 0
        self.g_best_name = ''  # 最优个体名字
        self.g_best_offer = np.zeros(Nb)
        self.g_best_history = []
        self.Traffic_demand = Traffic_demand
        self.M = M  # 最大迭代次数

        self.F = F  # 缩放因子Factor n=a+F*(b-c)
        self.CR = CR  # 交叉概率

        self.all_demand = sum(Traffic_demand)
        self.Popsize = 0  # popsize 当前粒子群个数
        self.initsize = initsize  # 初始化的粒子个数
        self.optimal = ''
        self.avg_usc = []  # 每一代USC
        self.avg_uscr = []  # rate

        self.avg_opc = []  # 每一代opc
        self.avg_opcr = []  # rate
        self.best_opc = []  # 每一代最优opc
        self.best_oscr = []

    # 往种群中插入一个个体
    def insert(self, individual):
        # self.overband(individual)
        self.population[individual.name] = individual
        # print(individual.name, end=" ")
        self.Popsize += 1

    # 往种群中移除一个个体
    def remove(self, name):
        if self.size() == 0: return
        del self.population[name]
        self.Popsize -= 1

    '''
    # 个体带宽超过最大限制，回落到最大值，种群整体下降
    def overband(self, individual):
        s_p = sum(individual.band)    #总带宽
        for i in range(Nb):                                 
            if individual.band[i] > limitP:
                individual.band[i] = s_p / Nb
        s_p = sum(individual.band)
        if s_p > Ptot:
            for i in range(Nb):
                individual.band[i] *= Ptot / s_p
        traffic_offer = None
        individual.update(traffic_offer)
    '''

    def size(self):
        return self.Popsize

    # 获取种群平均的 USC
    def get_avg_usc(self):
        avg_usc = 0
        for name in self.population:
            avg_usc += self.population[name].USC / self.size()
        return avg_usc

    # 获取种群平均的 OPC
    def get_avg_opc(self):
        avg_opc = 0
        for name in self.population:
            avg_opc += self.population[name].OPC / self.size()
        return avg_opc

    # 清空种群所有集合，临时状态，方便重新训练
    def clear(self):
        self.population.clear()
        self.optimal = ''
        self.avg_usc.clear()
        self.sorted_pop.clear()
        self.best_usc.clear()
        self.best_uscr.clear()
        self.avg_usc.clear()
        self.avg_uscr.clear()
        self.p_best = ''
        self.g_best = ''
        self.Popsize = 0

    def show_band_usc(self):
        USC = []
        bands = []
        for name in self.population:
            USC.append(self.population[name].USC)
            bands.append(self.population[name].avg_band)
        plt.subplot()
        plt.ylabel('band')
        plt.xlabel('USC')
        plt.plot(USC, bands, 'o', color='red', label='poplation')
        plt.legend()
        plt.xlim(0, 8000)
        plt.ylim(0, 600)
        plt.show()

    def get_deta_bandr(self):
        max_band = -10000
        min_band = 10000
        for name in self.population:
            max_band = max(max_band, self.population[name].avg_band)
            min_band = min(max_band, self.population[name].avg_band)
        return max_band - min_band

    def get_deta_USC(self):
        max_USC = -10000
        min_USC = 10000
        for name in self.population:
            max_USC = max(max_USC, self.population[name].USC)
            min_USC = min(min_USC, self.population[name].USC)
        return max_USC - min_USC

    # bandcodes长度为37list

    def init_population(self):  # 初始化种群

        for i in range(self.initsize):
            bandCodes = random_allocation()
            # print("bandCodes=",bandCodes)
            # band = fixed_allocation
            interFactor = util.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=6)
            # print("interFactor=",interFactor)
            reInterference = util.calculateInterference(beamQt=Nb, beamPower=self.power, beamDistance=self.reDistance,
                                                        interFactor=interFactor)
            # print("reInterference=",reInterference)
            # print("linkbudget=",linkbudget)
            band = util.getBand(bandCodes, twta_band_num=6, bandBase=[1, 1, 1, 1], bandInterval=50)
            # print("band=",band)
            SINR = util.calculateSINR(linkbudget, reInterference, self.power, N0, band)
            # print("SINR=",SINR)
            SINRDB = 10 * log10(SINR)  # SINR数量级大
            # print("SINRDB=",SINRDB)
            traffic_offer = util.capacityOffer(SINR, band) / (10 ** 6)
            # print("traffic_offer=",traffic_offer)
            # reInterference输出错误,self.reDistance为0
            name = 'pso-0-g-0-i-' + str(i)
            individual = Individual(self.Traffic_demand, bandCodes, traffic_offer, name, 1)
            self.insert(individual)
        self.g_best = self.population['pso-0-g-0-i-' + '0'].position
        self.g_best_name = 'pso-0-g-0-i-' + '0'
        self.g_bestfitness = self.population['pso-0-g-0-i-' + '0'].fitness
        self.g_best_offer = self.population['pso-0-g-0-i-' + '0'].Traffic_offer
        for name in self.population:
            # print("fitness=",self.population[name].USC)
            if self.population[name].USC < self.g_bestfitness:
                self.g_best = self.population[name].position
                self.g_best_name = name
                self.g_bestfitness = self.population[name].fitness
                self.g_best_offer = self.population[name].Traffic_offer
            self.population[name].best_fitness = self.population[name].fitness
            for i in range(Nb):
                self.population[name].velocity[i] = random.randint(-1, 1)

            # print(self.population[name].Traffic_offer)
        self.g_best_history.append(self.g_bestfitness)

    def update(self):  # 更新速度和位置

        for name in self.population:

            self.population[name].velocity = self.w * self.population[name].velocity + self.c1 * np.random.uniform(0,
                                                                                                                   1) * (
                                                         self.population[name].p_best - self.population[
                                                     name].position) + self.c2 * np.random.uniform(0, 1) * (
                                                         self.g_best - self.population[name].position)

            for i in range(Nb):
                # if self.population[name].velocity[i]<0 :
                #     self.population[name].velocity[i]=-1
                # if self.population[name].velocity[i]>0 :
                #     self.population[name].velocity[i]=1
                self.population[name].velocity[i] = int(self.population[name].velocity[i])  # 使速度为int
                if self.population[name].velocity[i] < -1:  # 限制速度
                    self.population[name].velocity[i] = -1
                elif self.population[name].velocity[i] > 1:
                    self.population[name].velocity[i] = 1
            self.population[name].position = self.population[name].position + self.population[name].velocity

            for i in range(Nb):

                if self.population[name].position[i] > 255:  # 带宽超出限额，下降到1023
                    self.population[name].position[i] = 255
                if self.population[name].position[i] < 0:  # 带宽小于0，上升到0
                    self.population[name].position[i] = 0
                if (self.population[name].Traffic_demand[i] > self.population[name].Traffic_offer[i]):
                    self.population[name].Pu[i] = self.population[name].Traffic_demand[i] - \
                                                  self.population[name].Traffic_offer[i]
                if (self.population[name].Traffic_demand[i] < self.population[name].Traffic_offer[i]):
                    self.population[name].Po[i] = self.population[name].Traffic_offer[i] - \
                                                  self.population[name].Traffic_demand[i]
            self.population[name].USC = sum(self.population[name].Pu)
            self.population[name].OPC = sum(self.population[name].Po)
            self.population[name].fitness = self.population[name].USC + self.population[name].OPC

            if self.population[name].fitness < self.population[name].best_fitness:  # 更新个体最优
                self.population[name].p_best = self.population[name].position
                self.population[name].best_fitness = self.population[name].fitness
            if self.population[name].best_fitness < self.g_bestfitness:  # 更新全局最优
                self.g_best = self.population[name].p_best
                self.g_best_name = name
                self.g_bestfitness = self.population[name].best_fitness
                self.g_best_offer = self.population[name].Traffic_offer

            # 更新同频干扰、信干噪比和Traffic_offer
            interFactor = util.calculateInterFactor(beamQt=Nb, bandCodes=self.population[name].position,
                                                    twta_band_num=6)
            reInterference = util.calculateInterference(beamQt=Nb, beamPower=self.power, beamDistance=self.reDistance,
                                                        interFactor=interFactor)
            band = util.getBand(bandCodes=self.population[name].position, twta_band_num=6, bandBase=[1, 1, 1, 1],
                                bandInterval=50)
            SINR = util.calculateSINR(linkbudget, reInterference, self.power, N0, band)
            SINRDB = 10 * log10(SINR)
            self.population[name].Traffic_offer = util.capacityOffer(SINRDB, band) / (10 ** 6)

            # if name=='pso-0-g-0-i-' + '0':
            #     print(name,"1potision:",self.population[name].position)
            #     print(name,"1velocity:",self.population[name].velocity)
            #     print(name,"1p_best:",self.population[name].p_best)
            #     # print(name,"1offer",self.population[name].Traffic_offer)
            #     print(name,"1fitness:",self.population[name].fitness)
        # self.g_best_history.append(self.g_bestfitness)

    def variation_crossover_select(self):

        for i in range(self.initsize - 1):  # 保证r1 r2 r3不同
            vPu = np.zeros(37)
            vPo = np.zeros(37)
            r1 = random.randint(0, self.initsize - 1)
            while r1 == i:
                r1 = random.randint(0, self.initsize - 1)
            r2 = random.randint(0, self.initsize - 1)
            while r2 == r1 or r2 == i:
                r2 = random.randint(0, self.initsize - 1)
            r3 = random.randint(0, self.initsize - 1)
            while r3 == r2 or r3 == r1 or r3 == i:
                r3 = random.randint(0, self.initsize - 1)
            # 变异
            v = self.population['pso-0-g-0-i-' + str(r1)].position + self.F * (
                        self.population['pso-0-g-0-i-' + str(r2)].position - self.population[
                    'pso-0-g-0-i-' + str(r3)].position)
            for j in range(Nb):
                v[j] = int(v[j])
                if v[j] > 255:
                    v[j] = 255
                if v[j] < 0:
                    v[j] = 0
            # 交叉
            drand = random.randint(0, 36)
            for j in range(Nb):
                cr = random.random()
                if cr < self.CR or j == drand:
                    v[j] = self.population['pso-0-g-0-i-' + str(i)].position[j]
            # 选择 计算v适应度
            interFactor = util.calculateInterFactor(beamQt=Nb, bandCodes=v, twta_band_num=6)
            reInterference = util.calculateInterference(beamQt=Nb, beamPower=self.power, beamDistance=self.reDistance,
                                                        interFactor=interFactor)
            band = util.getBand(bandCodes=v, twta_band_num=6, bandBase=[1, 1, 1, 1], bandInterval=50)
            SINR = util.calculateSINR(linkbudget, reInterference, self.power, N0, band)
            SINRDB = 10 * log10(SINR)
            vTraffic_offer = util.capacityOffer(SINR, band) / (10 ** 6)
            for j in range(Nb):
                if (Traffic_demand[j] > vTraffic_offer[j]):
                    vPu[j] = Traffic_demand[j] - vTraffic_offer[j]
                if (Traffic_demand[j] < vTraffic_offer[j]):
                    vPo[j] = vTraffic_offer[j] - Traffic_demand[j]
            vUSC = sum(vPu)
            vOPC = sum(vPo)
            vfitness = vUSC + vOPC
            if self.population['pso-0-g-0-i-' + str(i)].fitness > vfitness:
                self.population['pso-0-g-0-i-' + str(i)].position = v
                self.population['pso-0-g-0-i-' + str(i)].USC = vUSC
                self.population['pso-0-g-0-i-' + str(i)].OPC = vOPC
                self.population['pso-0-g-0-i-' + str(i)].fitness = vfitness
                self.population['pso-0-g-0-i-' + str(i)].Traffic_offer = vTraffic_offer

            # 更新
            if self.population['pso-0-g-0-i-' + str(i)].fitness < self.population[
                'pso-0-g-0-i-' + str(i)].best_fitness:  # 更新个体最优
                self.population['pso-0-g-0-i-' + str(i)].p_best = self.population['pso-0-g-0-i-' + str(i)].position
                self.population['pso-0-g-0-i-' + str(i)].best_fitness = self.population['pso-0-g-0-i-' + str(i)].fitness
            if self.population['pso-0-g-0-i-' + str(i)].best_fitness < self.g_bestfitness:  # 更新全局最优
                self.g_best = self.population['pso-0-g-0-i-' + str(i)].p_best
                self.g_best_name = 'pso-0-g-0-i-' + str(i)
                self.g_bestfitness = self.population['pso-0-g-0-i-' + str(i)].best_fitness
                self.g_best_offer = self.population['pso-0-g-0-i-' + str(i)].Traffic_offer
        self.g_best_history.append(self.g_bestfitness)

    def pso(self):
        pso_start = time.time()
        self.init_population()
        # for i in range(self.M):
        #     print("generation%i"%i)
        #     self.variation_crossover_select()
        #     print("g_best_history=",self.g_best_history)
        for i in range(self.M - 30):
            self.variation_crossover_select()
            print("generation%i" % i)
            print("g_best_history=", self.g_best_history)
        for i in range(self.M - 29, self.M):
            self.update()
            self.variation_crossover_select()
            print("generation%i" % i)
            print("g_best_history=", self.g_best_history)
        # for i in range(self.M):
        #     print("generation%i"%i)
        #     self.variation_crossover_select()
        #     self.update()
        #     print("g_best_history=",self.g_best_history)
        pso_end = time.time()
        pso_time = pso_start - pso_end
        print('Time:%f' % pso_time)
        print(self.g_best)
        print(self.g_best_offer)
        DrawDemandAndOffer(Traffic_demand, self.g_best_offer)
        DrawBestfitness(self.g_best_history)


# def data_init():
#     # satellite evironment initial
#     posi = pd.read_excel("beamcenterV1.xlsx")
#     lat_beam = np.array(posi["lat"][0:37])  # 获取维度之维度值
#     lon_beam = np.array(posi["lon"][0:37])  # 获取经度值
#     UT_posi = pd.read_excel("Cities_CHINA20181010.xlsx")
#     lat_UT = np.array(UT_posi["lat"][0:200])  # the position of fixed user ternimals
#     lon_UT = np.array(UT_posi["lon"][0:200])
#     UT = deque()  # 将所有终端的信息存入UT队列中
#     for i in range(len(lon_UT)):
#         UT.append((lon_UT[i], lat_UT[i], random.randint(1, 1)))  # random.randint（1，n）用来生成n种业务类型
#     return lat_beam, lon_beam, UT


def excel2m(path):  # 读excel数据转为矩阵函数
    data = xlrd.open_workbook(path)
    table = data.sheets()[0]  # 获取excel中第一个sheet表
    nrows = table.nrows  # 行数
    ncols = table.ncols  # 列数
    datamatrix = np.zeros((nrows, ncols))
    for x in range(ncols):
        cols = table.col_values(x)
        cols1 = np.matrix(cols)  # 把list转换为矩阵进行矩阵操作
        datamatrix[:, x] = cols1  # 把数据进行存储
    return datamatrix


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


def DrawBestfitness(g_best_history):
    x = list(range(0, len(g_best_history)))
    plt.plot(x, g_best_history, 'o--', linewidth=1)
    plt.xlabel('generation')
    plt.ylabel('fitness')
    plt.show()


# 随机带宽 10个带宽块，5个基准带宽，500/10=50Mhz，带宽的范围是 0 ~ 512 ，[1,1,1,1,1] + [0,1,0,1,1]

def random_allocation(Nb=37):
    bandCodes = np.zeros(Nb)
    bandbase = [1, 1, 1, 1]
    bandCode = 0
    for i in range(Nb):
        bandCode = random.randint(0, 63)
        bandI = util.reEncode(bandCode, 6, bandbase)
        bandCodes[i] = bandCode
    '''
    '''
    return bandCodes


def fixed_allocation(Nb=37):
    bandCodes = np.zeros(Nb)
    for i in range(Nb):
        bandCodes[i] = 1023
    return bandCodes


if __name__ == '__main__':
    path = "beamcenterV1.xls"
    beamPos = util.beamLocation(radius, 3)
    distance = util.beamDis(beamPos=beamPos, beamQt=Nb)

    #    beamPos=util.beamLocationLatAndLon(path)
    #    distance=util.beamDisLatAndLon(beamPos=beamPos,beamQt=Nb)
    print("distance=", distance)
    demand = np.array(transpose(excel2m("./915-2.xls")))
    Traffic_demand = 4 * demand[2]
    print("Traffic_demand=", Traffic_demand)
    pso = Pso(w=0.8, c1=2, c2=2, F=0.2, CR=0.8, Traffic_demand=Traffic_demand, initsize=500, reDistance=distance, M=150)
    pso.pso()