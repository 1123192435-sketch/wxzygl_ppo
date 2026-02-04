#file:F:\PyProjects\MBS resource allocation\dataset_build_power.py
from deap import creator, base, tools, algorithms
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
from concurrent.futures import ThreadPoolExecutor
from Pso_p import PSO  # 直接导入您编写的PSO类

dertaT = 30
# Satellite segment parameter
lonS = 20  # [deg] 卫星经度
latS = 0  # [deg] 卫星纬度，赤道上方
altS = 35786  # [km],卫星轨道高度GEO
f = 20  # GHz，ka工作频段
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
max_buffer = 0
band_intervals = [800, 900,1000]
# 功率分配 全频段复用


'''---------------------------------------demand----------------------------------------------'''
beamPos = myutil.beamLocation(radius, 3)
# print("beamPos:",beamPos)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
# print("distance=", distance)

mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名

columns = ['Index', 'Band', 'Fitness', 'Reward']
for i in range(37):
    columns.extend([f'Buffer_{i+1}'])
for i in range(37):
    columns.extend([f'Traffic_demand_{i+1}'])
for i in range(37):
    columns.extend([f'Power_{i+1}'])

df = pd.DataFrame(columns=columns)

buffer = np.zeros(37)

def demo_func(x):
    # bandCodes = np.ones(Nb)
    beampower = np.zeros(Nb)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for i in range(Nb):
        beampower[i] = x[i]
    # print("beampower=",beampower)
    # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=twta_band_num,
    #                                           bandBase=bandBase)
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
                                                  interFactor=interFactor)
    # band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
    band = np.ones(37) * bandInterval
    SINR = myutil.calculateSINR(linkbudget, reInterference, beampower, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)  # 返回值单位为Mbps
    for i in range(Nb):
        if (Traffic_demand[i] > Traffic_offer[i]):
            Pu[i] = Traffic_demand[i] - Traffic_offer[i]
        if (Traffic_demand[i] < Traffic_offer[i]):
            Po[i] = Traffic_offer[i] - Traffic_demand[i]
    USC = sum(Pu)
    OPC = sum(Po)
    # fitness = OPC + USC
    fitness = (OPC + USC) / sum(Traffic_demand)
    return fitness


def eval(individual):
    # print("individual_beforeeval=",individual)
    for i in range(Nb):
        if individual[i] > single_power_limitation:
            individual[i] = random.uniform(0, single_power_limitation)
        if individual[i] <= 0:
            individual[i] = random.uniform(0, single_power_limitation)

    if sum(individual[0:Nb]) > total_power_limitation:
        for i in range(Nb):
            individual[i] = math.floor(individual[i] * total_power_limitation / sum(individual[0:Nb]))
    # print("individual_aftereval=",individual)
    return demo_func(individual),

# 读取数据集并处理每一行
row_index = 0
for band_interval in band_intervals:
    bandInterval = band_interval

    for i in range(0, min(240, len(data_matrix[0]))):  # 处理最多240行数据
        print(f"Processing bandInterval {band_interval}, time slot {i}")
        Traffic_demand = data_matrix[:,i]
        new_row = {'Index': row_index, 'Band': bandInterval}
        for j in range(37):
            new_row[f'Traffic_demand_{j + 1}'] = Traffic_demand[j]
            new_row[f'Buffer_{j + 1}'] = buffer[j]
        Traffic_demand = Traffic_demand + buffer    #直接把buffer加到Traffic_demand上
        # print("Traffic_demand=",Traffic_demand)

        # 初始化PSO
        Pso = PSO(Nb, 200, bounds=(0, single_power_limitation), iter=80)
        # 运行PSO算法
        best_beampower, pso_fitness = Pso.run_with_threading(demo_func, 0.01, max_workers=4)
        best_beampower = np.array(best_beampower)

        print(f"PSO Fitness: {pso_fitness}")

        # 如果PSO的结果不够好(fitness > 0.01)，则使用遗传算法进一步优化
        if pso_fitness > 0.01:
            # 创建一个新的适应度类，用于最小化问题
            creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
            # 创建一个新的个体类，包含上面创建的适应度类作为一个属性
            creator.create("Individual", list, fitness=creator.FitnessMin)
            # 在工具箱中注册评估函数
            toolbox = base.Toolbox()
            toolbox.register("evaluate", eval)
            def init_individual(icls, size, pmin, pmax):
                part = [random.uniform(pmin, pmax) for _ in range(size)]
                return icls(part)
            def init_population(pcls, ind_init, n):
                return pcls(ind_init() for _ in range(n))
            currentPower = best_beampower
            toolbox.register("individual", init_individual, creator.Individual, size=Nb, pmin=0, pmax=single_power_limitation)
            toolbox.register("population", init_population, list, toolbox.individual)

            # 插入个体方法
            def init_individual_current(icls, content):
                return icls(content)

            for i in range(50):
                toolbox.register("individual_current", init_individual_current, creator.Individual)
            # toolbox.register("individual_current", init_individual_current, creator.Individual)
            toolbox.register("select", tools.selTournament, tournsize=3)
            toolbox.register("mate", tools.cxTwoPoint)
            # toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)
            toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1.0, indpb=0.2)
            # 初始化种群
            pop = toolbox.population(n=450)
            current_ind = toolbox.individual_current(currentPower)
            pop.append(current_ind)
            # 定义统计函数
            stats = tools.Statistics(key=lambda ind: ind.fitness.values)
            stats.register("avg", np.mean)
            stats.register("std", np.std)
            stats.register("min", np.min)
            stats.register("max", np.max)
            # 运行遗传算法
            pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.9, mutpb=0.1, ngen=60, stats=stats, verbose=True)

            # 获取遗传算法最优解
            best_ind_ga = tools.selBest(pop, 1)[0]
            ga_fitness = best_ind_ga.fitness.values[0]
            best_beampower = list(best_ind_ga[0:Nb])

            final_fitness = ga_fitness
        else:
            final_fitness = pso_fitness

        interFactorx = np.ones((Nb, Nb))
        reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=best_beampower, beamDistance=distance,
                                                       interFactor=interFactorx)
        bandx = np.ones(37) * bandInterval
        SINRx = myutil.calculateSINR(linkbudget, reInterferencex, best_beampower, N0, bandx)
        Traffic_offerx = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
        # endtime = time.time()
        print("best_beampower=", best_beampower)
        # DrawDemandAndOffer(Traffic_demand, Traffic_offerx)
        # print("Traffic_offerx=", Traffic_offerx)
        # 创建一个新的行，包含所有的元素

        new_row['Fitness'] = final_fitness
        new_row['Reward'] = max(0,1 - final_fitness)  # 添加reward列，值为1-fitness

        # 若有波束为满足，设置缓冲为未满足容量，若全部满足，当前缓存清空
        for j in range(37):
            if (Traffic_demand[j] > Traffic_offerx[j]):
                buffer[j] = Traffic_demand[j] - Traffic_offerx[j]
                if buffer[j] > max_buffer:
                    buffer[j] = 0        # 缓冲数据过多，丢包
            else :
                buffer[j] = 0
            new_row[f'Power_{j + 1}'] = best_beampower[j]

        df.loc[row_index] = new_row
        row_index += 1

        # print(df)
        df.to_csv('./data/dataset_pb_240_带宽800到1000.csv', index=False)
