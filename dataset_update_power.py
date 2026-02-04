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
from Pso_p import PSO

from Constants import *

bandBase=[]
twta_band_num=1
band_limitation= 511
total_power_limitation= 2000
single_power_limitation= 100
BandCodes=np.ones(37)
bandInterval=500

#功率分配 全频段复用
#更新数据集中的功率分配方案，尤其针对高适应度的数据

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



df = pd.read_csv('data/dataset_p_train_2025_01_02.csv')
Fitness = df.loc[:,'Fitness'].values

def demo_func(x):
    bandCodes = np.ones(Nb)
    beampower = np.zeros(Nb)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for i in range(Nb):
        beampower[i] = x[i]
    # print("beampower=",beampower)
    interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=twta_band_num,bandBase=bandBase)
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
                                                interFactor=interFactor)
    band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
    SINR = myutil.calculateSINR(linkbudget, reInterference, beampower, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)    #返回值单位为Mbps
    for i in range(Nb):
        if (Traffic_demand[i] > Traffic_offer[i]):
            Pu[i] = Traffic_demand[i] - Traffic_offer[i]
        if (Traffic_demand[i] < Traffic_offer[i]):
            Po[i] = Traffic_offer[i] - Traffic_demand[i]
    USC = sum(Pu)
    OPC = sum(Po)
    # fitness = OPC + USC
    fitness =(OPC + USC)/sum(Traffic_demand)
    # print("Traffic_demand_in demo=",Traffic_demand)
    return fitness


def eval(individual):
    # print("individual_beforeeval=",individual)
    for i in range(Nb):
        if individual[i] > single_power_limitation:
            individual[i] = random.uniform(0, single_power_limitation)
        if individual[i] <= 0:
            individual[i] = random.uniform(0, single_power_limitation)

    if sum(individual[0:Nb]) > total_power_limitation:
        for i in range (Nb):
            individual[i] = math.floor(individual[i] * total_power_limitation / sum(individual[0:Nb]))
    # print("individual_aftereval=",individual)
    return demo_func(individual),

for i in range(0, Fitness.shape[0]):
    row = df.loc[i]
    if row['Fitness'] > 0 and row['Fitness'] <= 0.01:
    # if Fitness[i]>0 and Fitness[i]<=0.015:
        continue
    updateFlag=False
    Demand = row.loc['Traffic_demand_1':'Traffic_demand_37'].values
    Buffer = row.loc['Buffer_1':'Buffer_37'].values
    Traffic_demand = Demand + Buffer
    # print('Traffic_demand=',Traffic_demand)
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
    currentPower = row.loc['Power_1':'Power_37'].values
    toolbox.register("individual", init_individual, creator.Individual, size=Nb, pmin=0, pmax=7)
    toolbox.register("population", init_population, list, toolbox.individual)
    #插入个体方法
    def init_individual_current(icls, content):
        return icls(content)
    toolbox.register("individual_current", init_individual_current, creator.Individual)

    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)
    # 初始化种群
    pop = toolbox.population(n=500)
    current_ind = toolbox.individual_current(currentPower)
    pop.append(current_ind)
    # 定义统计函数
    stats = tools.Statistics(key=lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)
    # 运行遗传算法
    pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.9, mutpb=0.1, ngen=50, stats=stats, verbose=True)
    # 打印最优解
    best_ind = tools.selBest(pop, 1)[0]
    # print("Best individual is %s, %s" % (best_ind, best_ind.fitness.values))
    best_beampower = best_ind[0:Nb]

    # currentPower = row.loc['Power_1':'Power_37'].values
    # print("currentPower=",currentPower)
    # Pso = PSO(Nb, 200, bounds=(0, 100), iter=100)
    # Pso.insert_particle(currentPower)
    # Pso.insert_particle(np.zeros(Nb))
    # best_beampower, fitness = Pso.run(demo_func, 0.01)

    interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
                                               bandBase=bandBase)
    reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=currentPower, beamDistance=distance,
                                                   interFactor=interFactorx)
    bandx = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    SINRx = myutil.calculateSINR(linkbudget, reInterferencex, currentPower, N0, bandx)
    Traffic_offer = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)








'''---------------------------------------下面都是旧的，不太能用了----------------------------------------------'''
# for i in range(0, 5427):
#     row = df.loc[i]
#     if row['Fitness'] > 0 and row['Fitness'] <= 0.03:
#     # if Fitness[i]>0 and Fitness[i]<=0.015:
#         continue
#     updateFlag=False
#     # print("i=",i)
#     # row = df.loc[i]
#     # print('Fitness=',row.loc['Fitness'])
#     Demand = row.loc['Traffic_demand_1':'Traffic_demand_37'].values
#     Buffer = row.loc['Buffer_1':'Buffer_37'].values
#     Traffic_demand = Demand + Buffer
#     # print('Traffic_demand=',Traffic_demand)
#     # # 创建一个新的适应度类，用于最小化问题
#     # creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
#     # # 创建一个新的个体类，包含上面创建的适应度类作为一个属性
#     # creator.create("Individual", list, fitness=creator.FitnessMin)
#     # # 在工具箱中注册评估函数
#     # toolbox = base.Toolbox()
#     # toolbox.register("evaluate", eval)
#     # def init_individual(icls, size, pmin, pmax):
#     #     part = [random.uniform(pmin, pmax) for _ in range(size)]
#     #     return icls(part)
#     # def init_population(pcls, ind_init, n):
#     #     return pcls(ind_init() for _ in range(n))
#     # currentPower = row.loc['Power_1':'Power_37'].values
#     # toolbox.register("individual", init_individual, creator.Individual, size=Nb, pmin=0, pmax=7)
#     # toolbox.register("population", init_population, list, toolbox.individual)
#     # #插入个体方法
#     # def init_individual_current(icls, content):
#     #     return icls(content)
#     # toolbox.register("individual_current", init_individual_current, creator.Individual)
#     #
#     # toolbox.register("select", tools.selTournament, tournsize=3)
#     # toolbox.register("mate", tools.cxTwoPoint)
#     # toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)
#     # # 初始化种群
#     # pop = toolbox.population(n=500)
#     # current_ind = toolbox.individual_current(currentPower)
#     # pop.append(current_ind)
#     # # 定义统计函数
#     # stats = tools.Statistics(key=lambda ind: ind.fitness.values)
#     # stats.register("avg", np.mean)
#     # stats.register("std", np.std)
#     # stats.register("min", np.min)
#     # stats.register("max", np.max)
#     # # 运行遗传算法
#     # pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.9, mutpb=0.1, ngen=50, stats=stats, verbose=True)
#     # # 打印最优解
#     # best_ind = tools.selBest(pop, 1)[0]
#     # # print("Best individual is %s, %s" % (best_ind, best_ind.fitness.values))
#     # best_beampower = best_ind[0:Nb]
#
#     currentPower = row.loc['Power_1':'Power_37'].values
#     # print("currentPower=",currentPower)
#     # Pso = PSO(Nb, 200, bounds=(0, 100), iter=100)
#     # Pso.insert_particle(currentPower)
#     # Pso.insert_particle(np.zeros(Nb))
#     # best_beampower, fitness = Pso.run(demo_func, 0.01)
#
#     interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
#                                                bandBase=bandBase)
#     reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=currentPower, beamDistance=distance,
#                                                    interFactor=interFactorx)
#     bandx = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
#     SINRx = myutil.calculateSINR(linkbudget, reInterferencex, currentPower, N0, bandx)
#     Traffic_offer = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
#
#     for j in range(Nb):
#         if Traffic_offer[j] / Traffic_demand[j] < 0.5 or Traffic_offer[j] / Traffic_demand[j] > 1.5:
#             updateFlag = True
#             break
#
#     if updateFlag:
#         print('i=', i)
#         # Pso = PSO(Nb, 200, bounds=(0, 100), iter=100)
#         # Pso.insert_particle(currentPower)
#         # Pso.insert_particle(np.zeros(Nb))
#         # best_beampower, fitness = Pso.run(demo_func, 0.01)
#
#         # 创建一个新的适应度类，用于最小化问题
#         creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
#         # 创建一个新的个体类，包含上面创建的适应度类作为一个属性
#         creator.create("Individual", list, fitness=creator.FitnessMin)
#         # 在工具箱中注册评估函数
#         toolbox = base.Toolbox()
#         toolbox.register("evaluate", eval)
#         def init_individual(icls, size, pmin, pmax):
#             part = [random.uniform(pmin, pmax) for _ in range(size)]
#             return icls(part)
#         def init_population(pcls, ind_init, n):
#             return pcls(ind_init() for _ in range(n))
#         currentPower = row.loc['Power_1':'Power_37'].values
#         toolbox.register("individual", init_individual, creator.Individual, size=Nb, pmin=0, pmax=7)
#         toolbox.register("population", init_population, list, toolbox.individual)
#         #插入个体方法
#         def init_individual_current(icls, content):
#             return icls(content)
#         toolbox.register("individual_current", init_individual_current, creator.Individual)
#
#         toolbox.register("select", tools.selTournament, tournsize=3)
#         toolbox.register("mate", tools.cxTwoPoint)
#         toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)
#         # 初始化种群
#         pop = toolbox.population(n=500)
#         current_ind = toolbox.individual_current(currentPower)
#         pop.append(current_ind)
#         # 定义统计函数
#         stats = tools.Statistics(key=lambda ind: ind.fitness.values)
#         stats.register("avg", np.mean)
#         stats.register("std", np.std)
#         stats.register("min", np.min)
#         stats.register("max", np.max)
#         # 运行遗传算法
#         pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.9, mutpb=0.1, ngen=50, stats=stats, verbose=True)
#         # 打印最优解
#         best_ind = tools.selBest(pop, 1)[0]
#         # print("Best individual is %s, %s" % (best_ind, best_ind.fitness.values))
#         best_beampower = best_ind[0:Nb]
#
#
#         interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
#                                                    bandBase=bandBase)
#         reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=best_beampower, beamDistance=distance,
#                                                        interFactor=interFactorx)
#         bandx = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
#         SINRx = myutil.calculateSINR(linkbudget, reInterferencex, best_beampower, N0, bandx)
#         Traffic_offer = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
#
#         # print("best_beampower=", best_beampower)
#         # DrawDemandAndOffer(Traffic_demand, Traffic_offerx)
#
#         # 创建一个新的行，包含所有的元素
#         row['Index'] = i
#         # row['Fitness'] = fitness
#         row['Fitness'] = best_ind.fitness.values[0]
#         for j in range(37):
#             row[f'Power_{j + 1}'] = best_beampower[j]
#         print(row)
#         df.loc[i] = row
#         # print(df)
#         df.to_parquet('dataset_p_updated.parquet', index=False)
#         df.to_csv('dataset_p_updated.csv', index=False)
