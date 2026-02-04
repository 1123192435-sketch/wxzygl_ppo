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


#功率分配 全频段复用
#检查数据集中计算是否正确

'''---------------------------------------demand----------------------------------------------'''
beamPos = myutil.beamLocation(radius, 3)
# print("beamPos:",beamPos)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
# print("distance=", distance)


filepath = 'data/dataset_pb_11.csv'
df = pd.read_csv(filepath)
Fitness = df.loc[:,'Fitness'].values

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

if __name__ == '__main__':
    original_count = len(df)
    # 去除Index重复的行，保留第一次出现的行
    df = df.drop_duplicates(subset=['Index'], keep='first').copy()
    # 重置索引，避免索引错位
    df = df.reset_index(drop=True)
    removed_count = original_count - len(df)
    print(f"原始数据: {original_count} 行，去重后: {len(df)} 行，删除了 {removed_count} 行重复数据")

    # 遍历处理每一行
    for i in range(len(df)):
        row = df.iloc[i]
        bandInterval = row['Band']
        Demand = row.loc['Traffic_demand_1':'Traffic_demand_37'].values
        Buffer = row.loc['Buffer_1':'Buffer_37'].values
        currentPower = row.loc['Power_1':'Power_37'].values
        Traffic_demand = Demand + Buffer
        fitness = demo_func(currentPower)
        # 使用 iloc 按位置更新，避免索引错位
        df.iloc[i, df.columns.get_loc('Fitness')] = fitness
        df.iloc[i, df.columns.get_loc('Reward')] = max(0, 1 - fitness)

    df.to_csv(filepath, index=False)