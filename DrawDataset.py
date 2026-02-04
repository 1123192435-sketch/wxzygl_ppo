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
import scipy.io
from myutil import DrawDemandAndOffer

from Constants import *

bandBase=[]
twta_band_num=1
band_limitation= 511
total_power_limitation= 2000
single_power_limitation= 100
BandCodes=np.ones(37)
bandInterval=500

#画出数据集中的需求和提供容量柱状图

beamPos = myutil.beamLocation(radius, 3)
# print("beamPos:",beamPos)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
# print("distance=", distance)
df = pd.read_csv('dataset_p_updated.csv')

for i in range (45,46):
    # print('i=',i)
    row=df.iloc[i]
    buffer=row['Buffer_1':'Buffer_37'].values
    demand=row['Traffic_demand_1':'Traffic_demand_37'].values
    Traffic_demand = demand + buffer
    beampower=row['Power_1':'Power_37'].values

    pu=np.zeros(37)
    po=np.zeros(37)
    bandCodes = np.ones(37)
    interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=bandCodes, twta_band_num=twta_band_num,bandBase=bandBase)
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
                                                    interFactor=interFactor)
    band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    SINR = myutil.calculateSINR(linkbudget, reInterference, beampower, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)    #返回值单位为Mbps
    # print(Traffic_demand)
    DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    time.sleep(2)

    # for j in range(Nb):
    #     if Traffic_offer[j] / Traffic_demand[j] < 0.5 or Traffic_offer[j] / Traffic_demand[j] > 1.5:
    #         print('i=',i)
    #         DrawDemandAndOffer(Traffic_demand, Traffic_offer)



