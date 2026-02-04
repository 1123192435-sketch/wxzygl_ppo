import math
import os

import numpy as np
import pandas as pd
import scipy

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
OBO = 5  # 固定参数不管
# NB= 1.412537545*1e-12               #dBW 噪声功率 其实就是No * Band
T = 207  # 温度，华氏度
K = 1.380649e-23  # 空间自由传播系数
Ptot = 2000  # W,卫星星载总功率 33dBW , dBW=10log(W)
Nb = 37  # 波束个数 Number beam 意思，以前师兄师姐写的，其实容易和 NB 搞混，建议改成BeamQt，beam quantity
N0 = 3.981071705534986e-21  # 高斯白噪声功率谱密度  功率谱密度为-174dBm/Hz ---- dBm和w的换算需要学一下
c = 3*10**8 # 光速


# 如果不用 excel的经纬度的波束坐标，此函数生成 六边形 37波束波束阵列，配合color方法多色复用使用,roud=3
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

# path= "beamcenterV1.xlsx"
def beamLocationLatAndLon(path):
    posi = pd.read_excel(path)
    lat_beam = np.array(posi["lat"][0:37])  # 获取维度之维度值
    lon_beam = np.array(posi["lon"][0:37])  # 获取经度值
    beam_pos = np.transpose(np.array([lat_beam, lon_beam]))
    return beam_pos


# 以实际横纵坐标计算i和j的距离，km，适用于 六边形 阵列
def distanceCalculate(posI, posJ):
    delta_pos = posI - posJ
    distance = np.sqrt(np.sum(np.square(delta_pos)))
    return distance


# 以经纬度计算距离，km，适用于 excel 获得的 经纬度坐标
def distanceCalculateLatAndLon(lat1, lon1, lat2, lon2, R):
    distance = R * np.arccos(np.cos(lat1 * math.pi / 180) * np.cos(lat2 * math.pi / 180)
                             * np.cos((lon2 - lon1) * math.pi / 180) + np.sin(lat1 * math.pi / 180)
                             * np.sin(lat2 * math.pi / 180))
    return distance


# beamPos=np.zeros((beamQt, 2))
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

def beamDisLatAndLon(beamPos, beamQt=None):
    if beamQt is None: beamQt = 37
    beamDistance = np.zeros((beamQt, beamQt))
    for i in range(beamQt):
        for j in range(i + 1, beamQt):
            distance = distanceCalculateLatAndLon(beamPos[i][0], beamPos[i][1], beamPos[j][0],
                                                  beamPos[j][1], R)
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


# frequency 中心频率，也就是那个20 Ghz，c是光速  L = 4pi * d * f / c
def calculateFreeLinkLoss(frequency, distance, c):
    free_link_loss = 20 * np.log10((frequency * (10 ** 9) * 4 * np.pi * distance * (10 ** 3)) / c)
    #print("free_link_loss=",free_link_loss)
    return free_link_loss


def getLinkBudget(free_link_loss):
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
    return bandI


# bandInterval 带宽块宽度 Mhz,bandCodes一维矩阵，每个波束的带宽十进制编码，
def getBand(bandCodes, twta_band_num, bandBase, bandInterval):
    band = np.zeros(len(bandCodes))
    for i in range(len(bandCodes)):
        bandI = reEncode(bandCodes[i], twta_band_num, bandBase)
        band[i] = bandI.count(1) * bandInterval
    return band

    # beamQt=37


def calculateInterFactor(beamQt, bandCodes,twta_band_num):
    interFactor = np.zeros((beamQt, beamQt))
    for i in range(beamQt):
        for j in range(i + 1, beamQt):
            bandI = reEncode(bandCodes[i],twta_band_num,bandBase=[1,1,1,1])
            bandJ = reEncode(bandCodes[j],twta_band_num,bandBase=[1,1,1,1])
            #print(bandJ)
            bandICount = bandI.count(1)             #计算bandI中使用的带宽块个数
            bandJCount = bandJ.count(1)
            # print(np.sum([bandI, bandJ], axis=0))
            overlap = list(np.sum([bandI, bandJ], axis=0)).count(2)         #计算bandI和bandJ的重叠带宽块个数
            # print(overlap)
            # # 改善叠频系数
            interFactor[i][j] = overlap / bandICount                #波束i对j的叠频系数
            interFactor[j][i] = overlap / bandJCount
    return interFactor


def calculateInterference(beamQt, beamPower, beamDistance, interFactor):
    reInterference = np.zeros((beamQt, beamQt))
    for i in range(beamQt):
        power = beamPower[i]

        for j in range(i + 1, beamQt):
            # util为提取的工具方法集
            free_link_loss = calculateFreeLinkLoss(frequency=f, distance=beamDistance[i][j], c=c)
            # linkbudget=getLinkBudget(free_link_loss)
            transAntennaGain = typeAngle(beamDistance[i][j],
                                         2 * beam_radius)
            interference = math.pow(10, ((transAntennaGain - free_link_loss + G_R - OBO) / 10))
            # print("interference=",interference)
            reInterference[i][j] = beamPower[i] * interference   #波束i对j的干扰
            reInterference[j][i] = beamPower[j] * interference   #波束j对i的干扰
            # 如果考虑不均匀同频，加系数
            reInterference[i][j] *= interFactor[i][j]
            reInterference[j][i] *= interFactor[j][i]
    return reInterference


# 计算信干燥比，linkBudget链路预算，reInterference其他波束对该波束的干扰大小[...]，NO高斯白噪声功率谱密度，band波束带宽
def calculateSINR(linkBudget, reInterference, power, NO, band):
    SINR = np.zeros(len(power))
    for i in range(len(power)):
        C = power[i] * linkBudget
        N = band[i] * NO * pow(10, 6)
        I = sum(reInterference[i])
        SINR[i] = C / (I + N)
    return SINR


# SINR 信干燥比，band带宽，都是一个list或者numpy矩阵
def capacityOffer(SINR, band):
    CAP_Offer = np.zeros(len(band))
    for i in range(len(band)):
        CAP_Offer[i] = band[i] * 1e6 * np.log2(1 + SINR[i])
    return CAP_Offer


# Capacity_beam_dvbs2算出的spectrum_efficiency * band就是offer,单位记得统一
def capacityOfferDVBS2(SINR, band):
    Spectrum_Efficiency = Capacity_beam_dvbs2(SINR)
    CAP_Offer = Spectrum_Efficiency * np.array(band)
    return CAP_Offer


# 数据标准归一化，data数据，表现为 矩阵 或者 list
def standardNormal(data):
    mind = np.min(data)
    maxd = np.max(data)
    dataMin = np.ones(data.shape) * mind
    if maxd - mind == 0: return data
    return (data - dataMin) / (maxd - mind)


# 计算DVB-S2的频谱效率,SINR是一个list或者numpy矩阵，可以开箱即用
def Capacity_beam_dvbs2(SINR):
    # 第一步，将SNR转为Es/N0
    # SNR = np.array(SNR)
    # print(SNR)
    # for i in range(len(SNR)):
    # SNR_real = 10 ** (SNR / 10)  # 将dB值转化为实数值
    SNR_real = np.array(SINR)
    roll_off = 0.35  # 滚降因子暂取0.35
    Rs2W = 1 / (1 + roll_off)  # 基于公式：W=Rs*(1+alpha)
    EsN0_real = SNR_real / Rs2W
    EsN0 = 10 * np.log10(EsN0_real)  # 转为db值 numpy.ndarry
    # print('EsN0', EsN0)
    # 第二步，根据标准中Es/N0映射为频谱效率
    EsN0_list = [-2.35, -1.24, -0.30, 1.00, 2.23, 3.10, 4.03, 4.68, 5.18,
             5.50, 6.62, 7.91, 8.97, 10.21, 11.03,
             11.61, 12.89, 13.64, 14.28, 15.69, 16.05]
    Spectrum_efficiency_list = [0.490243, 0.656448, 0.789412, 0.988858, 1.188304, 1.322253, 1.487473, 1.587196,
                            1.654663, 1.779991, 1.980636, 2.228124, 2.637201,
                            2.966728, 3.165623,
                            3.300184, 3.523143, 3.951571, 4.119540, 4.397854, 4.453027]
    #idx_abs = [0] * len(EsN0)
    idx = [0] * len(EsN0)
    idx_min = [0] * len(EsN0)
    spectrum_efficiency = []
    EsN0_list = np.array(EsN0_list)
    for j in range(len(EsN0)):
        idx_abs = (abs(EsN0_list - EsN0[j]))
        # idx_abs = idx_abs[j].tolist()
        idx[j] = min(idx_abs)  # float
        idx_min[j] = idx_abs.index(idx[j])
        spectrum_efficiency.append(Spectrum_efficiency_list[idx_min[j]])
    # print('spectrum_efficiency', spectrum_efficiency)
    return spectrum_efficiency


# 四色复用，见论文 a two stage .....
def fourColor():
    beamColor = [1, 2, 3, 4, 2, 3, 4, 1, 4, 1, 2, 1, 3, 1, 4, 1, 2, 1, 3, 2, 3, 2, 3, 4, 3, 4, 2, 4, 2, 3, 2, 3, 4, 3,
                 4, 2, 4]
    return beamColor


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