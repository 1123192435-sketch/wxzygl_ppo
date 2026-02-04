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
import myutil
import openpyxl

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
linkbudget = 2.8741236388314805 * 10 ** (-9)
power = np.ones(Nb) * 2000 / 37


bandBase=[1,1]
twta_band_num=8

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



path = "beamcenterV1.xls"
beamPos = util.beamLocation(radius, 3)
# print("beamPos:",beamPos)
distance = util.beamDis(beamPos=beamPos, beamQt=Nb)
demand = np.array(transpose(excel2m("./915-2.xls")))
Traffic_demand = 3*demand[2]
print("distance=", distance)
print("Traffic_demand=",Traffic_demand)


def demo_func(x):
    bandCodes = np.zeros(Nb)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for i in range(Nb):
        bandCodes[i] = x[i]
    interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=twta_band_num,bandBase=bandBase)
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                interFactor=interFactor)
    band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=50)
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    SINRDB = 10 * log10(SINR)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)

    for i in range(Nb):

        if bandCodes[i] > 255:  # 带宽超出限额，下降到1023
            bandCodes[i] = 255
        if bandCodes[i] < 0:  # 带宽小于0，上升到0
            bandCodes[i] = 0
        if (Traffic_demand[i] > Traffic_offer[i]):
            Pu[i] = Traffic_demand[i] - Traffic_offer[i]
        if (Traffic_demand[i] < Traffic_offer[i]):
            Po[i] = Traffic_offer[i] - Traffic_demand[i]
    USC = sum(Pu)
    OPC = sum(Po)
    fitness = OPC + USC
    return fitness


# from sko.DE import DE
# de=DE(func=demo_func,n_dim=37,F=0.5,size_pop=100,max_iter=50,lb=np.zeros(Nb),ub=np.ones(Nb)*63 )
# best_x,best_y=de.run()
# interFactorx=myutil.calculateInterFactor(beamQt=Nb,bandCodes=best_x,twta_band_num=6,bandBase=bandBase)
# reInterferencex=myutil.calculateInterference(beamQt=Nb,beamPower=power,beamDistance=distance,interFactor=interFactorx)
# bandx=myutil.getBand(best_x,twta_band_num=6, bandBase=[1,1,1,1], bandInterval=50)
# SINRx=myutil.calculateSINR(linkbudget,reInterferencex,power,N0,bandx)
# SINRDBx=10*log10(SINRx)
# Traffic_offerx=myutil.capacityOffer(SINRx,bandx)/(10**6)
# endtime=time.time()
# print("Time:",endtime-starttime)
# print('best_x:', best_x, '\n', 'best_y:', best_y)
# print("generation_best_Y=",de.generation_best_Y)
# DrawDemandAndOffer(Traffic_demand,Traffic_offerx)
# DrawBestfitness(de.generation_best_Y)

# from sko.PSO import PSO
# pso=PSO(func=demo_func,n_dim=37,pop=500,max_iter=100,lb=np.zeros(Nb),ub=np.ones(Nb)*63,w=0.9,c1=2,c2=2)
# best_x,best_y=pso.run()
# interFactorx=myutil.calculateInterFactor(beamQt=Nb,bandCodes=best_x,twta_band_num=6,bandBase=bandBase)
# reInterferencex=myutil.calculateInterference(beamQt=Nb,beamPower=power,beamDistance=distance,interFactor=interFactorx)
# bandx=myutil.getBand(best_x,twta_band_num=6, bandBase=[1,1,1,1], bandInterval=50)
# SINRx=myutil.calculateSINR(linkbudget,reInterferencex,power,N0,bandx)
# SINRDBx=10*log10(SINRx)
# Traffic_offerx=myutil.capacityOffer(SINRDBx,bandx)/(10**6)
# # print('best_x is ', pso.gbest_x, 'best_y is', pso.gbest_y)
# print(pso.gbest_y_hist)
# endtime=time.time()
# print("Time:",endtime-starttime)
# DrawDemandAndOffer(Traffic_demand,Traffic_offerx)
# DrawBestfitness(pso.gbest_y_hist)


from sko.GA import GA
from sko.operators import crossover

ga = GA(func=demo_func, n_dim=37, size_pop=300, max_iter=100, prob_mut=0.001, lb=np.zeros(Nb), ub=np.ones(Nb) * 255,
        precision=np.ones(Nb, dtype=int))
ga.register(operator_name='crossover', operator=crossover.crossover_2point_prob, crossover_prob=0.9)
best_x, best_y = ga.run()
interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=best_x, twta_band_num=twta_band_num,bandBase=bandBase)
reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                             interFactor=interFactorx)
bandx =myutil.getBand(best_x, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=50)
SINRx = myutil.calculateSINR(linkbudget, reInterferencex, power, N0, bandx)
# SINRDBx = 10 * log10(SINRx)
Traffic_offerx = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
# spectrum_efficiency=myutil.Capacity_beam_dvbs2(SINRx)
# print("spectrum_efficiency=",spectrum_efficiency)
endtime = time.time()
print("Time:", endtime - starttime)
print('best_x:', best_x, '\n', 'best_y:', best_y)
# print("generation_best_Y=",ga.generation_best_Y)
DrawDemandAndOffer(Traffic_demand, Traffic_offerx)
DrawBestfitness(ga.generation_best_Y)

# from sko.SA import SA
# sa=SA(func=demo_func,x0=np.ones(Nb),lb=np.zeros(Nb),ub=np.ones(Nb)*63,precision=np.ones(Nb,dtype=int))
# best_x,best_y=sa.run()
# interFactorx=myutil.calculateInterFactor(beamQt=Nb,bandCodes=best_x,twta_band_num=6,bandBase=bandBase)
# reInterferencex=myutil.calculateInterference(beamQt=Nb,beamPower=power,beamDistance=distance,interFactor=interFactorx)
# bandx=myutil.getBand(best_x,twta_band_num=6, bandBase=[1,1,1,1], bandInterval=50)
# SINRx=myutil.calculateSINR(Nb,reInterferencex,power,N0,bandx)
# SINRDBx=10*log10(SINRx)
# Traffic_offerx=myutil.capacityOffer(SINRDBx,bandx)/(10**7)
# endtime=time.time()
# print("Time:",endtime-starttime)
# print('best_x:', best_x, '\n', 'best_y:', best_y)
# print("generation_best_Y=",sa.generation_best_Y)
# DrawDemandAndOffer(Traffic_demand,Traffic_offerx)
# DrawBestfitness(sa.generation_best_Y)

# from sko.AFSA import AFSA
# afsa=AFSA(func=demo_func,n_dim=37,size_pop=100,max_iter=100,max_try_num=100,precision=np.ones(Nb,dtype=int))
# best_x,best_y=afsa.run()
# interFactorx=myutil.calculateInterFactor(beamQt=Nb,bandCodes=best_x,twta_band_num=6,bandBase=bandBase)
# reInterferencex=myutil.calculateInterference(beamQt=Nb,beamPower=power,beamDistance=distance,interFactor=interFactorx)
# bandx=myutil.getBand(best_x,twta_band_num=6, bandBase=[1,1,1,1], bandInterval=50)
# SINRx=myutil.calculateSINR(Nb,reInterferencex,power,N0,bandx)
# SINRDBx=10*log10(SINRx)
# Traffic_offerx=myutil.capacityOffer(SINRDBx,bandx)/(10**7)
# endtime=time.time()
# print("Time:",endtime-starttime)
# print('best_x:', best_x, '\n', 'best_y:', best_y)
# print("generation_best_Y=",afsa.generation_best_Y)
# DrawDemandAndOffer(Traffic_demand,Traffic_offerx)
# DrawBestfitness(afsa.generation_best_Y)

# wb=openpyxl.load_workbook('DemandandBand.xlsx')
# ws=wb['Sheet1']
# for i in range(Nb):
#     ws.append((Traffic_demand[i],best_x[i]))
# wb.save('DemandandBand.xlsx')