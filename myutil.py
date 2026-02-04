import math
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import torch

# 参考参数
altS = 35786  # [km],卫星轨道高度GEO 接近6倍地球半径，高中同步轨道卫星高度计算....
f = 20  # GHz，ka工作频段
Band_tot = 500  # MHZ, 系统总的可用带宽
Ant_Type = 'ITU-R S672-4 Circular'  # GEO卫星，圆形单馈源天线'ITU-R S672-4 Circular', 'ATaD_p389_n1'
G_T = 52  # dBi，卫星天线发射功率增益
R = 6400  # Km 地球半径
G_R = 41.7  # dB , 地面终端接收天线增益
Pth = -110  # dBm ,终端的功率阈值
beam_radius = 350  # [km],beam radius 波束半径
beam_round = 3  # 波束环，从中心开始 三环
Beam_Width = 2 * beam_radius  # 波束宽度，即直径     #根据单位不同值不同，如果是角度 [deg] ,波宽为1°，如果是地面距离 [km] 为700
#color = 4   多波束频率复用因子
C2N_Max = 15  # dB
OBO = 5  # 功率放大器输出功率回退  降低pa输出功率，使其在线性区，计算接收和干扰都考虑
# NB= 1.412537545*1e-12               #dBW 噪声功率 其实就是No * Band
T = 207  # 温度，华氏度
K = 1.380649e-23  # 空间自由传播系数
Ptot = 2000  # W,卫星星载总功率 33dBW , dBW=10log(W)
Nb = 37  # 波束个数 Number beam 意思，以前师兄师姐写的，其实容易和 NB 搞混，建议改成BeamQt，beam quantity
N0 = 3.981071705534986e-21  # 高斯白噪声功率谱密度  功率谱密度为-174dBm/Hz ---- dBm和w的换算需要学一下
c = 3*10**8 # 光速

L_F = 92.45 + 20 * math.log10(altS * f)  # dB 自由空间传输损耗----值约209.54
LinkGain = G_T + G_R - L_F - OBO  # 单位：dB，卫星链路的功率增益系数

def beamLocation(beam_radius, round=None):  # 返回波束的位置坐标
    if round is None: round = 3
    D = math.sqrt(3) * beam_radius  # 相邻波束中心的距离
    beam_sum = 1 + 3 * round * (round + 1)
    beam_pos = np.zeros((beam_sum, 2))

    for i in range(1, round + 1):  # 遍历每圈，每圈生成的波束构成六边形
        counter = 1 + 3 * i * (i - 1)
        for j in range(1, 6 * i + 1):
            if ((counter + j - 1) < beam_sum):
                if ((j - 1) % i == 0):  # 六边形顶点上的波束
                    beam_pos[counter + j - 1][0] = i * D * math.cos((math.ceil(j / i) - 1) * (math.pi) / 3)
                    beam_pos[counter + j - 1][1] = i * D * math.sin((math.ceil(j / i) - 1) * (math.pi) / 3)
                else:
                    beam_pos[counter + j - 1][0] = beam_pos[counter + j - 2][0] + \
                                                   D * math.cos((math.ceil(j / i) + 1) * (math.pi) / 3)
                    beam_pos[counter + j - 1][1] = beam_pos[counter + j - 2][1] + \
                                                   D * math.sin((math.ceil(j / i) + 1) * (math.pi) / 3)
            else:
                break
    return beam_pos

def drawBeams(beam_pos):  #画波束位置图
    # 创建一个新的图形
    plt.figure()

    # 绘制每个波束的位置为圆心，beam_radius为半径的圆
    for i, pos in enumerate(beam_pos):
        circle = plt.Circle((pos[0], pos[1]), beam_radius, fill=False)
        plt.gca().add_artist(circle)
        # plt.text(pos[0], pos[1], str(i), ha='center', va='center')  # 添加文本 每个圆的中心

    # 设置图形的标题和坐标轴标签
    plt.title('Beam Locations')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    # 设置坐标轴的范围
    # plt.xlim(beam_pos[:, 0].min() - beam_radius, beam_pos[:, 0].max() + beam_radius)
    # plt.ylim(beam_pos[:, 1].min() - beam_radius, beam_pos[:, 1].max() + beam_radius)
    plt.xlim(beam_pos[:, 0].min() - beam_radius -50 , beam_pos[:, 0].max() + beam_radius+50)
    plt.ylim(beam_pos[:, 1].min() - beam_radius-50 , beam_pos[:, 1].max() + beam_radius+50)
    # 设置坐标轴的比例
    plt.gca().set_aspect('equal')
    # 显示图形
    plt.show()

# 以实际横纵坐标计算i和j的距离，km，适用于 六边形 阵列
def distanceCalculate(posI, posJ):
    delta_pos = posI - posJ
    distance = np.sqrt(np.sum(np.square(delta_pos)))
    return distance
def beamDis(beamPos, beamQt=None):
    if beamQt is None: beamQt = 37
    beamDistance = np.zeros((beamQt, beamQt))
    for i in range(beamQt):
        for j in range(i + 1, beamQt):
            distance = distanceCalculate(beamPos[i], beamPos[j])
            # print("beamdis=",distance)
            beamDistance[i][j] = distance
            beamDistance[j][i] = distance
    return beamDistance

# 计算某波束受干扰后的G_T，基本只与distance有关 ，antenna_Type 默认 ITU-R S672-4 Circular（可以不设置，直接删掉了参数），beamwidth 波宽
def typeAngle(distance, beamwidth):
    # freeLinkLoss = free_linkloss  # 自由空间损耗 dB
    off_axis_T = distance  # 轴偏长度
    Xmtr_Angle_OffAxis = off_axis_T / beamwidth  # 轴偏角度 deg
    Gm = 41.6
    fai_b = beamwidth / 2  # 波宽的一半
    a = 2.88
    b = 6.32
    Ls = -25
    Gain_Sat_Tx = Gm

    if (off_axis_T < fai_b):
        Gain_Sat_Tx = Gm
    elif (off_axis_T >= fai_b and off_axis_T <= a * fai_b):
        Gain_Sat_Tx = Gm - 3 * (off_axis_T / fai_b) ** 2
    elif off_axis_T > a * fai_b and off_axis_T <= b * fai_b:
        Gain_Sat_Tx = Gm + Ls
    elif off_axis_T > b * fai_b:
        Gain_Sat_Tx = max(Gm + Ls + 20 - 25 * math.log10(off_axis_T), 0)

    return Gain_Sat_Tx

def calculateFreeLinkLoss(frequency, distance, c): #传入单位frequency Ghz, distance km 约为209.53663525125188
    free_link_loss = 20 * np.log10((frequency * (10 ** 9) * 4 * np.pi * distance * (10 ** 3)) / c)
    # free_link_loss = 20 * np.log10(frequency * (10 ** 9)*distance * (10 ** 3)/c)+21.98
    #print("free_link_loss=",free_link_loss)
    return free_link_loss  # 返回值单位为dB


def getLinkBudget(free_link_loss):  # 传入自由空间损耗，返回链路预算（线性）
    return 10 ** ((G_T + G_R - OBO - free_link_loss) / 10)


# 如果要用遗传算法，编码方式可以自己改，不一定要十进制
# bandCode 带宽编码 十进制，反编码成 Mhz ,twta_band_num带宽块个数，如 7= [1,1,1],即3个带宽块
# bandBase 基础带宽 二进制形式 如 50Mhz为一个块，基础带宽300Mhz，6个带宽块，则 基础带宽为bandBase=[1,1,1,1,1,1] or 63(十进制)  ，没有基础带宽则为空list[]
def reEncode(bandCode, twta_band_num, bandBase=None):
    if bandBase is None:
        bandBase = []
    bandI = toBinaryList(bandCode)
    #assert twta_band_num >= len(bandI)
    bandI.extend([0] * (twta_band_num - len(bandI)))
    bandI.extend(bandBase)
    return bandI    #返回一个二进制列表


# bandInterval 带宽块宽度 Mhz,bandCodes一维矩阵，每个波束的带宽十进制编码，  返回带宽多少MHz
def getBand(bandCodes, twta_band_num, bandBase, bandInterval):
    band = np.zeros(len(bandCodes))
    for i in range(len(bandCodes)):
        bandI = reEncode(bandCodes[i], twta_band_num, bandBase)
        band[i] = bandI.count(1) * bandInterval
    return band

    # beamQt=37


def calculateInterFactor(beamQt, bandCodes,twta_band_num,bandBase):
    interFactor = np.zeros((beamQt, beamQt))
    for i in range(beamQt):
        for j in range(i + 1, beamQt):
            bandI = reEncode(bandCodes[i],twta_band_num,bandBase=bandBase)
            bandJ = reEncode(bandCodes[j],twta_band_num,bandBase=bandBase)
            # print("bandI=",bandI)
            # print("bandJ=",bandJ)
            bandICount = bandI.count(1)
            bandJCount = bandJ.count(1)
            # print(np.sum([bandI, bandJ], axis=0))
            overlap = list(np.sum([bandI, bandJ], axis=0)).count(2)
            # print("overlap=",overlap)
            # # 改善叠频系数
            interFactor[i][j] = overlap / bandICount
            interFactor[j][i] = overlap / bandJCount
    return interFactor


def calculateInterference(beamQt, beamPower, beamDistance, interFactor):
    reInterference = np.zeros((beamQt, beamQt))
    for i in range(beamQt):
        # power = beamPower[i]

        for j in range(i + 1, beamQt):
            # free_link_loss = calculateFreeLinkLoss(frequency=f, distance=altS, c=c)
            free_link_loss = 209.53663525125188
            # linkbudget=getLinkBudget(free_link_loss)
            transAntennaGain = typeAngle(beamDistance[i][j],
                                         2 * beam_radius)
            interference = math.pow(10, ((transAntennaGain - free_link_loss + G_R - OBO) / 10))
            # print("interference=",interference)
            reInterference[i][j] = beamPower[i] * interference
            reInterference[j][i] = beamPower[j] * interference
            # 如果考虑不均匀同频，加系数
            reInterference[i][j] *= interFactor[i][j]
            reInterference[j][i] *= interFactor[j][i]
    # print("reInterference=", reInterference)
    return reInterference


# 计算信干燥比，linkBudget链路预算，reInterference其他波束对该波束的干扰大小[...]，NO高斯白噪声功率谱密度，band波束带宽
def calculateSINR(linkBudget, reInterference, power, NO, band):
    SINR = np.zeros(len(power))
    for i in range(len(power)):
        S = power[i] * linkBudget
        # print("S=", S)
        N = band[i] * NO * pow(10, 6)
        I = sum(reInterference[i])
        # print("I=", I)
        SINR[i] = S / (I + N)
    # print("SINR=", SINR)
    return SINR


# SINR 信干燥比，band带宽，都是一个list或者numpy矩阵
def capacityOffer(SINR, band):
    CAP_Offer = np.zeros(len(band))
    for i in range(len(band)):
        CAP_Offer[i] = band[i] * 1e6 * np.log2(1 + SINR[i])
    return CAP_Offer        #返回值单位为bps


def standardNormal(data):
    mind = np.min(data)
    maxd = np.max(data)
    dataMin = np.ones(data.shape) * mind
    if maxd - mind == 0: return data
    return (data - dataMin) / (maxd - mind)

# 数字转二进制
def toBinaryList(num):
    a = num
    b = []
    c = 0
    while a != 0:
        t = int(a % 2)
        b.append(t)
        a = a // 2
        c += t
    return b

def toBinaryStr(num):
    return ''.join(str(i) for i in toBinaryList(num))


def toDecimal(list):
    sum = 0
    for i in range(len(list)):
        sum += list[i] * (2 ** i)
    return sum

def fourColor():
    beamColor = [1, 2, 3, 4, 2, 3, 4, 1, 4, 1, 2, 1, 3, 1, 4, 1, 2, 1, 3, 2, 3, 2, 3, 4, 3, 4, 2, 4, 2, 3, 2, 3, 4, 3,
                 4, 2, 4]
    return beamColor
def getMin(a,b):
    if a>b:
        return b
    else:
        return a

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
    plt.ylabel('Capacity[Mbps]', fontsize=16)
    plt.legend(loc=0)
    plt.show()

def powerNormalize(power):
    """
    将功率从 [0, 100] 范围映射到 [-1, 1] 范围
    :param power: 原始功率值，范围 [0, 100]
    :return: 归一化后的功率值，范围 [-1, 1]
    """
    # 线性映射: normalized = 2 * (power - min) / (max - min) - 1
    # 其中 min=0, max=100
    if isinstance(power, (list, np.ndarray, torch.Tensor)):
        normalized = 2 * np.array(power) / 100 - 1
    else:
        normalized = 2 * power / 100 - 1
    return normalized

def powerUnnormalize(power):
    """
    将功率从 [-1, 1] 范围映射回 [0, 100] 范围
    :param power: 归一化后的功率值，范围 [-1, 1]
    :return: 原始功率值，范围 [0, 100]
    """
    # 线性映射: original = (power + 1) * (max - min) / 2 + min
    # 其中 min=0, max=100
    if isinstance(power, (list, np.ndarray, torch.Tensor)):
        unnormalized = (np.array(power) + 1) * 100 / 2
    else:
        unnormalized = (power + 1) * 100 / 2
    return unnormalized


if __name__ == '__main__':
    beam_pos = beamLocation(beam_radius, beam_round)
    # print(beam_pos)
    # print(beam_pos.shape)
    drawBeams(beam_pos)
    beamDistance=beamDis(beam_pos, Nb)
    # print(beamDistance)
    # interFactors=calculateInterFactor(2, bandCodes=np.array([15,56]), twta_band_num=8, bandBase=[1, 1])
    # print(interFactors)
    # interferences=calculateInterference(beamQt=2, beamPower=np.array([100,100]), beamDistance=np.array([[0,350],[350,0]]), interFactor=interFactors)
    # print(interferences)
    # free_link_loss=calculateFreeLinkLoss(frequency=f, distance=altS, c=c)
    # print(free_link_loss)
    # linkbudget=getLinkBudget(free_link_loss)
    # print(linkbudget)
    # print(getBand(np.ones(37),1,[],500))
    print(toBinaryList(24))
    print(toDecimal([0, 0, 0, 1, 1]))
    # print(toBinaryStr(256))
    # print(reEncode(257,twta_band_num=9,bandBase=[1]))
    pass