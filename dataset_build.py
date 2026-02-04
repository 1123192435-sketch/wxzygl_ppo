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
from Constants import *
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

# starttime = time.time()
bandBase=[1]
twta_band_num=3
band_limitation= 7
power_floor=10
total_power_limitation= 2000
single_power_limitation= 100
bandInterval=125
#前37位为带宽分配，后37位功率分配的数据集产生 包含缓存
#buffer是上一时隙未服务的缓存，此时刻和请求一起服务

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

'''---------------------------------------demand----------------------------------------------'''
beamPos = myutil.beamLocation(radius, 3)
# print("beamPos:",beamPos)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
# print("distance=", distance)

mat_data = scipy.io.loadmat('requests/request.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request']  # 替换为您在MAT文件中的变量名

columns = ['Index', 'Fitness']

buffer=np.zeros(Nb)

for i in range(37):
    columns.extend([f'Buffer_{i+1}'])
for i in range(37):
    columns.extend([f'Traffic_demand_{i+1}'])
for i in range(37):
    columns.extend([f'Band_{i+1}'])
for i in range(37):
    columns.extend([f'Power_{i+1}'])
df = pd.DataFrame(columns=columns)
# df = pd.read_csv('dataset_pb.csv')

def demo_func(x):
    bandCodes = np.zeros(Nb)
    beampower = np.zeros(Nb)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for i in range(Nb):
        bandCodes[i] = x[i]
        beampower[i] = x[i + Nb]
    # print("bandCodes=",bandCodes)
    # print("beampower=",beampower)
    interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=twta_band_num,
                                              bandBase=bandBase)
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
                                                  interFactor=interFactor)
    band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    SINR = myutil.calculateSINR(linkbudget, reInterference, beampower, N0, band)

    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)  # 返回值单位为Mbps
    # print("Traffic_offer=",Traffic_offer)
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
        if individual[i] > band_limitation:  # 带宽超出限额，下降
            individual[i] = random.randint(0, band_limitation)
        if individual[i] < 0:  # 带宽小于0
            individual[i] = random.randint(0, band_limitation)
        if individual[i + Nb] > single_power_limitation:
            individual[i + Nb] = random.uniform(power_floor, single_power_limitation)
        if individual[i + Nb] <= 0:
            individual[i + Nb] = random.uniform(power_floor, single_power_limitation)

    if sum(individual[Nb:2 * Nb]) > total_power_limitation:
        for i in range(Nb):
            individual[i + Nb] = math.floor(individual[i + Nb] * total_power_limitation / sum(individual[Nb:2 * Nb]))
    # print("individual_aftereval=",individual)
    return demo_func(individual),



for i in range(0, 240):
    print("i=",i)
    Traffic_demand = 2*data_matrix[:,i%240]
    for j in range(37):
            scale_factor = np.random.normal(1, 0.1)
            Traffic_demand[j] = Traffic_demand[j] * scale_factor
    # print("original_Traffic_demand=",Traffic_demand)
    new_row = {'Index': i}
    for j in range(37):
        new_row[f'Traffic_demand_{j + 1}'] = Traffic_demand[j]
        new_row[f'Buffer_{j + 1}'] = buffer[j]
    print("buffer=",buffer)
    Traffic_demand = Traffic_demand + buffer    #直接把buffer加到Traffic_demand上
    # print("Traffic_demand=",Traffic_demand)

    # 创建一个新的适应度类，用于最小化问题
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    # 创建一个新的个体类，包含上面创建的适应度类作为一个属性
    creator.create("Individual", list, fitness=creator.FitnessMin)



    # 在工具箱中注册评估函数
    toolbox = base.Toolbox()
    toolbox.register("evaluate", eval)
    # 使用进程池的map函数来并行地对种群中的每个个体应用评估函数

    def init_individual(icls, size, pmin, pmax, smin, smax):
        part1 = [random.randint(pmin, pmax) for _ in range(size//2)]
        part2 = [random.uniform(smin, smax) for _ in range(size//2)]
        # print("individual=",icls(part1 + part2))
        return icls(part1 + part2)

    def init_population(pcls, ind_init, n):
        return pcls(ind_init() for _ in range(n))

    toolbox.register("individual", init_individual, creator.Individual, size=2*Nb, pmin=0, pmax=band_limitation, smin=power_floor, smax=single_power_limitation)
    toolbox.register("population", init_population, list, toolbox.individual)

    # 注册选择，交叉和变异操作
    toolbox.register("select", tools.selTournament, tournsize=3)

    def custom_crossover(ind1, ind2): # 带宽和功率分别交叉操作
        # print("ind1_before_custom_crossover=",ind1)
        # print("ind2_before_custom_crossover=",ind2)
        ind1[:Nb], ind2[:Nb] = tools.cxTwoPoint(ind1[:Nb], ind2[:Nb])
        ind1[Nb:2*Nb], ind2[Nb:2*Nb] = tools.cxTwoPoint(ind1[Nb:2*Nb], ind2[Nb:2*Nb])
        # print("ind1_after_custom_crossover=",ind1)
        # print("ind2_after_custom_crossover=",ind2)
        return ind1, ind2

    toolbox.register("mate", custom_crossover)

    def custom_mutate(ind, indpb):
        ind[:Nb], = tools.mutUniformInt(ind[:Nb], low=0, up=band_limitation, indpb=indpb)
        ind[Nb:], = tools.mutUniformInt(ind[Nb:], low=power_floor, up=single_power_limitation, indpb=indpb)
        return ind,
    toolbox.register("mutate",custom_mutate, indpb=0.05)

    # 初始化种群
    pop = toolbox.population(n=500)

    # 定义统计函数
    stats = tools.Statistics(key=lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # 运行遗传算法
    pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.8, mutpb=0.15, ngen=60, stats=stats, verbose=True)

    # 打印最优解
    best_ind = tools.selBest(pop, 1)[0]
    # print("Best individual is %s, %s" % (best_ind, best_ind.fitness.values))
    best_bandCodes = best_ind[:Nb]
    best_beampower = best_ind[Nb:2*Nb]
    interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=best_bandCodes, twta_band_num=twta_band_num,bandBase=bandBase)
    reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=best_beampower, beamDistance=distance,
                                                 interFactor=interFactorx)
    bandx =myutil.getBand(best_bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    SINRx = myutil.calculateSINR(linkbudget, reInterferencex, best_beampower, N0, bandx)
    Traffic_offerx = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
    # endtime = time.time()
    print("best_bandCodes=",best_bandCodes)
    print("best_beampower=",best_beampower)
    DrawDemandAndOffer(Traffic_demand, Traffic_offerx)
    # print("Traffic_offerx=",Traffic_offerx)
    # print("Time:", endtime - starttime)
    # 创建一个新的行，包含所有的元素

    new_row['Fitness'] = best_ind.fitness.values[0]
    #若有波束为满足，设置缓冲为未满足容量，若全部满足，当前缓存清空
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offerx[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offerx[j]
            if buffer[j] > 200:
                buffer[j] = buffer[j] - 200         #缓冲数据过多，丢包
        else :
            buffer[j] = 0
        new_row[f'Band_{j + 1}'] = best_bandCodes[j]
        new_row[f'Power_{j + 1}'] = best_beampower[j]
    df.loc[i] = new_row
    print(df)
    df.to_parquet('dataset_pb_3twta.parquet',index=False)
    df.to_csv('dataset_pb_3twta.csv',index=False)