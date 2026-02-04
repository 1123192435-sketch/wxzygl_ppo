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
# bandInterval=500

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


filepath = 'data/dataset_700_request_240_1_0.5_tune.csv'
df = pd.read_csv(filepath)
Fitness = df.loc[:,'Fitness'].values
print("length:",Fitness.shape[0])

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
new_df = pd.DataFrame()
for i in range(0, Fitness.shape[0]):
    print("i=", i)
    row = df.loc[i].copy()
    if row['Fitness'] > 0 and row['Fitness'] <= 0.02:
    # if Fitness[i]>0 and Fitness[i]<=0.015:
        new_df = pd.concat([new_df, row.to_frame().T], ignore_index=True)
        continue

    updateFlag=False
    bandInterval = row.loc['Band']
    Demand = row.loc['Traffic_demand_1':'Traffic_demand_37'].values
    Buffer = row.loc['Buffer_1':'Buffer_37'].values
    currentPower = row.loc['Power_1':'Power_37'].values
    Traffic_demand = Demand + Buffer

    Pso = PSO(Nb, 200, bounds=(0, 100), iter=80)
    Pso.insert_particle(currentPower)
    Pso.insert_particle(np.zeros(Nb))
    # best_beampower, stage2_fitness = Pso.run(demo_func, 0.01)
    best_beampower, pso_fitness = Pso.run_with_threading(demo_func, 0.01)
    best_beampower = np.array(best_beampower)
    ga_fitness = float('inf')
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
        toolbox.register("individual", init_individual, creator.Individual, size=Nb, pmin=0, pmax=7)
        toolbox.register("population", init_population, list, toolbox.individual)


        # 插入个体方法
        def init_individual_current(icls, content):
            return icls(content)


        for i in range(50):
            toolbox.register("individual_current", init_individual_current, creator.Individual)
        # toolbox.register("individual_current", init_individual_current, creator.Individual)
        toolbox.register("select", tools.selTournament, tournsize=3)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1.0, indpb=0.2)        # 初始化种群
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
        pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.9, mutpb=0.1, ngen=50, stats=stats, verbose=True)
        # 打印最优解
        best_ind = tools.selBest(pop, 1)[0]
        ga_fitness = best_ind.fitness.values[0]

        if ga_fitness < pso_fitness:
            best_beampower = best_ind[0:Nb]
            best_beampower = np.array(best_beampower)

    if pso_fitness <= 0.01:
        # 如果PSO结果已经很好，使用PSO的结果
        final_beampower = best_beampower
        final_fitness = pso_fitness
    else:
        # 检查遗传算法是否改善了结果
        if ga_fitness < pso_fitness:
            final_beampower = best_beampower
            final_fitness = ga_fitness
        else:
            # 如果GA没有改善或未执行，保留原始结果
            final_beampower = currentPower
            final_fitness = row['Fitness']
    try:
        # 确保所有字段都正确设置
        for j in range(37):
            row[f'Power_{j + 1}'] = float(final_beampower[j])  # 确保转换为正确类型
        row['Fitness'] = float(final_fitness)
        row['Reward'] = float(max(0, 1 - final_fitness))

        # 添加到new_df
        new_df = pd.concat([new_df, pd.DataFrame([row])], ignore_index=True)
    except Exception as e:
        print(f"处理第{i}行时出错: {e}")
        # 即使出错也保留原始行
        new_df = pd.concat([new_df, pd.DataFrame([df.loc[i].copy()])], ignore_index=True)

    # 将修改后的行赋值回DataFrame
    df.loc[i] = row
    # new_df = pd.concat([new_df, row.to_frame().T], ignore_index=True)
    # df.to_csv('data/dataset_pb_1103.csv', index=False)
new_df.to_csv('data/dataset_700_request_240_1_0.5_tune1.csv', index=False)