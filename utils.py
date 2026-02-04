import os

import numpy as np
import math
import matplotlib.pyplot as plt
import scipy
import copy
import pandas as pd
import scipy.io as scio


def DrawTrafficMatch(Traffic_demand, Traffic_offer, name=None):
    Nb = len(Traffic_demand)
    index = np.arange(Nb)
    fig = plt.figure(figsize=(12, 9))  # 画出各波束的容量图
    ax = fig.add_subplot(111)
    bar_width = 0.28
    ax.set_xlim(-bar_width, Nb + bar_width)
    # plt.ylim(0, 600)
    plt.bar(index, Traffic_demand, bar_width, color='gray', label='demand')
    plt.bar(index + bar_width, Traffic_offer, bar_width, color='black', label='BH')
    # plt.bar(index + bar_width * 2, to, bar_width, edgecolor='black',linewidth=0.5,color='white', label='固定功率分配的供给容量(总功率1700W)')
    plt.legend(loc=0)
    plt.xlabel('beam', fontsize=16)
    plt.ylabel('capacity [Mbps]', fontsize=16)
    plt.show()


def getRandomRequest(cellNum, stepNum, loc=2000):
    scale = loc * 0.15
    avgs = np.random.normal(loc, scale, cellNum)
    # print(avgs)
    requests = np.zeros((1, cellNum, stepNum))
    for i in range(cellNum):
        low = avgs[i] * 0.8
        high = avgs[i] * 1.2
        requests[0, i, :] = np.random.uniform(low, high, stepNum)

    return requests.transpose((2, 1, 0))


def extra(pei):
    #对Excel文件中的数据进行上采样，即通过线性插值增加数据点的数量。参数 pei 决定了插值的密度。例如，如果 pei 是2，那么每两个原始数据点之间将插入一个新的数据点
    loadPath = "./initdata/data_sandian_test1.xlsx"
    table = pd.read_excel(loadPath, header=None)
    datas = np.array(list(table.iloc)[0:37]).T
    n_datas = np.zeros((datas.shape[0] * pei - pei + 1, datas.shape[1]))
    for i in range(datas.shape[0] * pei - pei):
        k = math.floor(i / pei)
        n_datas[i, :] = datas[k, :] + (datas[k + 1, :] - datas[k, :]) * ((i % pei) / pei)
    n_datas[n_datas.shape[0] - 1, :] = datas[datas.shape[0] - 1, :]
    d = {"data": n_datas}
    path = "./initdata/data_" + str(n_datas.shape[0]) + "_sandian.mat"
    # scio.savemat(path, d)
    plt.figure()
    plt.plot(np.arange(n_datas.shape[0]), np.average(n_datas, axis=1))
    plt.show()
    return n_datas


def maxNormal(data):
    if np.max(data) == 0: return data
    return data / np.max(data)


def toBinaryList(num):#十进制转二进制，返回列表,从左到右由低位向高位
    a = num
    b = []
    c = 0
    while a != 0:
        t = a % 2
        b.append(t)
        a = a // 2
        c += t
    return b


def fourColor():
    beamColor = [1, 2, 3, 4, 2, 3, 4, 1, 4, 1, 2, 1, 3, 1, 4, 1, 2, 1, 3, 2, 3, 2, 3, 4, 3, 4, 2, 4, 2, 3, 2, 3, 4, 3,
                 4, 2, 4]
    return beamColor


def distanceCalculateLatAndLon(lat1, lon1, lat2, lon2, R):
    distance = R * np.arccos(np.cos(lat1 * math.pi / 180) * np.cos(lat2 * math.pi / 180)
                             * np.cos((lon2 - lon1) * math.pi / 180) + np.sin(lat1 * math.pi / 180)
                             * np.sin(lat2 * math.pi / 180))
    return distance


def quantization():
    return


def beamLocationLatAndLon(path):
    posi = pd.read_excel(path)
    lat_beam = np.array(posi["lat"][0:37])  # 获取维度之维度值
    lon_beam = np.array(posi["lon"][0:37])  # 获取经度值
    beam_location = np.transpose(np.array([lat_beam, lon_beam]))
    return beam_location


def getOffer(beamChoose, beamAgent):
    beamAgent.beamChoose = beamChoose
    band = beamAgent.beamBand
    beamAgent.calculateInterFactor()
    beamAgent.calculateInterference(True)
    SINR = calculateSINR(beamAgent.agentPara.link_budget, beamAgent.reInterference,
                         beamAgent.beamPower,
                         beamAgent.agentPara.N0, band)
    Spectrum_Efficiency = np.array(Capacity_beam_dvbs2(SINR))
    offers = Spectrum_Efficiency * np.array(band)
    return offers


def calculateSNR(linkBudget, power, NO, band):
    SNR = np.zeros(len(power))
    for i in range(len(power)):
        C = power[i] * linkBudget
        N = band[i] * NO * pow(10, 6)
        SNR[i] = C / N
    return SNR


def getOfferIdeal(link_budget, power, band, NO):
    SNR = calculateSNR(link_budget, power, NO, band)
    Spectrum_Efficiency = np.array(Capacity_beam_dvbs2(SNR))
    offers = Spectrum_Efficiency * np.array(band)
    return offers


def distanceCalculate(posI, posJ):
    delta_pos = posI - posJ
    distance = np.sqrt(np.sum(np.square(delta_pos)))
    return distance


def beamLocation(beam_radius, round):  # 返回波束的位置坐标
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


def typeAngle(antenna_Type, distance, beamwidth):
    # freeLinkLoss = free_linkloss  # 自由空间损耗 dB
    off_axis_T = distance  # 轴偏长度
    Xmtr_Angle_OffAxis = off_axis_T / beamwidth  # 轴偏角度 deg
    Gm = 41.6
    fai_b = beamwidth / 2  # 波宽的一半
    a = 2.88
    b = 6.32
    Ls = -25
    Gain_Sat_Tx = Gm
    if antenna_Type == 'ITU-R S672-4 Circular':  # GEO卫星，圆形单馈源天线

        if (off_axis_T < fai_b):
            Gain_Sat_Tx = Gm
        elif (off_axis_T >= fai_b and off_axis_T <= a * fai_b):
            Gain_Sat_Tx = Gm - 3 * (off_axis_T / fai_b) ** 2
        elif off_axis_T > a * fai_b and off_axis_T <= b * fai_b:
            Gain_Sat_Tx = Gm + Ls
        elif off_axis_T > b * fai_b:
            Gain_Sat_Tx = max(Gm + Ls + 20 - 25 * math.log10(off_axis_T), 0)
    elif antenna_Type == 'ATaD_p389_n1':
        # 该天线模型下，选择口径30m，载频2GHz，对应的波宽为0.3632度。
        fai = np.pi * 30 / (3e8 / 2e9) * np.sin(np.deg2rad(Xmtr_Angle_OffAxis))  # 30m口径天线，2GHz载频#################
        Gmax = 10 ** (40 / 10)  # Max Gain=40dBi########
        min_resolution = np.sqrt(7e-8)  # 防止在0度的时候无法得出天线增益
        n = 1
        # fai_l=len(fai)
        # Jnp1_fai=[]
        # for i in range(fai_l):  #未修改完成

        Jnp1_fai = scipy.special.jn(n + 1, abs(fai + min_resolution))
        # Jnp1_fai[i] = scipy.signal.bessel(n+1, abs(fai[i]+min_resolution))     ####贝塞尔函数besselj(第一类贝塞尔函数)
        gain = Gmax * (2 ** (n + 1) * math.factorial(n + 1) * Jnp1_fai / abs(fai + min_resolution) ** (
                n + 1)) ** 2  ########^改为**
        gain_dB = 10 * np.log10(gain)
        Gain_Sat_Tx = gain_dB - 40
    else:
        print('暂不支持此天线类型')

    Gain_Sat_Tx = Gain_Sat_Tx  # 天线增益归一化
    return Gain_Sat_Tx


def standardNormal(data):
    mind = np.min(data)
    maxd = np.max(data)
    dataMin = np.ones(data.shape) * mind
    if maxd - mind == 0: return data
    return (data - dataMin) / (maxd - mind)


def calculateSINR(linkBudget, reInterference, power, NO, band):
    SINR = np.zeros(len(power))
    for i in range(len(power)):
        C = power[i] * linkBudget
        N = band[i] * NO * pow(10, 6)
        I = sum(reInterference[i])
        if I < 0:
            print(" error ")
        SINR[i] = C / (I + N)
    return SINR


# 空间自由链路损耗,频率（ghz），距离(km),光速(m/s)
def calculateFreeLinkLoss(frequency, distance, c):
    return 20 * np.log10((frequency * 10 ** 9 * 4 * np.pi * distance * 10 ** 3) / c)


# band单位 mhz，offer单位 bps
def capacityOffer(SINR, band):
    CAP_Offer = np.zeros(len(band))
    for i in range(len(band)):
        CAP_Offer[i] = band[i] * 1e6 * np.log2(1 + SINR[i])
    return CAP_Offer


# SINR 单位 比率
def Capacity_beam_dvbs2(SINR):
    # 第一步，将SNR转为Es/N0
    # SNR = np.array(SNR)
    # print(SNR)
    # for i in range(len(SNR)):
    # SNR_real = 10 ** (SNR / 10)  # 将dB值转化为实数值
    SNR_real = np.array(SINR)
    roll_off = 0.35  # 滚降因子暂取0.35
    # Rs2W = 1 / (1 + roll_off)  # 基于公式：W=Rs*(1+alpha)
    # EsN0_real = SNR_real / Rs2W
    EsN0_real = SNR_real * (1 + roll_off)
    EsN0 = 10 * np.log10(EsN0_real)  # 转为db值 numpy.ndarry
    # print('EsN0', EsN0)
    # 第二步，根据标准中Es/N0映射为频谱效率
    # EsN0_list = [-2.35, -1.24, -0.30, 1.00, 2.23, 3.10, 4.03, 4.68, 5.18, 6.20,
    #              6.42, 5.50, 6.62, 7.91, 9.35, 10.69, 10.98, 8.97, 10.21, 11.03,
    #              11.61, 12.89, 13.13, 12.73, 13.64, 14.28, 15.69, 16.05]
    # Spectrum_efficiency_list = [0.490243, 0.656448, 0.789412, 0.988858, 1.188304, 1.322253, 1.487473, 1.587196,
    #                             1.654663, 1.766451,
    #                             1.788612, 1.779991, 1.980636, 2.228124, 2.478562, 2.646012, 2.679207, 2.637201,
    #                             2.966728, 3.165623,
    #                             3.300184, 3.523143, 3.567342, 3.703295, 3.951571, 4.119540, 4.397854, 4.453027]

    EsN0_list = [-2.35, -1.24, -0.30, 1.00, 2.23, 3.10, 4.03, 4.68, 5.18,
                 5.50, 6.62, 7.91, 8.97, 10.21, 11.03,
                 11.61, 12.89, 13.64, 14.28, 15.69, 16.05]
    Spectrum_efficiency_list = [0.490243, 0.656448, 0.789412, 0.988858, 1.188304, 1.322253, 1.487473, 1.587196,
                                1.654663, 1.779991, 1.980636, 2.228124, 2.637201,
                                2.966728, 3.165623,
                                3.300184, 3.523143, 3.951571, 4.119540, 4.397854, 4.453027]

    # idx_abs = [0] * len(EsN0)
    idx = [0] * len(EsN0)
    idx_min = [0] * len(EsN0)
    spectrum_efficiency = []
    EsN0_list = np.array(EsN0_list)
    for j in range(len(EsN0)):
        idx_abs = (abs(EsN0_list - EsN0[j])).tolist()
        # idx_abs[j] = idx_abs[j].tolist()
        idx[j] = min(idx_abs)  # float

        idx_min[j] = idx_abs.index(idx[j])
        spectrum_efficiency.append(Spectrum_efficiency_list[idx_min[j]])
    # print('spectrum_efficiency', spectrum_efficiency)
    return spectrum_efficiency


if __name__ == '__main__':
    # EsN0_list = [-2.35, -1.24, -0.30, 1.00, 2.23, 3.10, 4.03, 4.68, 5.18,
    #              5.50, 6.62, 7.91,  8.97, 10.21, 11.03,
    #              11.61, 12.89,   13.64, 14.28, 15.69, 16.05]
    # Spectrum_efficiency_list = [0.490243, 0.656448, 0.789412, 0.988858, 1.188304, 1.322253, 1.487473, 1.587196,
    #                             1.654663,  1.779991, 1.980636, 2.228124, 2.637201,
    #                             2.966728, 3.165623,
    #                             3.300184, 3.523143,   3.951571, 4.119540, 4.397854, 4.453027]
    # plt.figure()
    # plt.plot(EsN0_list,Spectrum_efficiency_list,'.')
    # plt.show()
    datas = extra(18)
    print(datas.shape)
    plt.figure()
    plt.plot(np.average(datas[1360:2640, :], axis=1))
    plt.show()
    path = "./initdata/data_little_sandian.mat"
    # scio.savemat(path, {"data":datas[1360:2640, :]})
    # path = "./initdata/data_12800_random_sandian.mat"
    # data_arrival = np.zeros((12800, 37, 1))
    # for i in range(10):
    #     requests = getRandomRequest(37, 1280, loc=200 + 40 * i)
    #     data_arrival[i * 1280: (i + 1) * 1280, :, :] = requests
    # plt.figure()
    # plt.plot(np.average(data_arrival[:,:,0],axis=1))
    # plt.show()
    # scio.savemat(path,{"data":data_arrival})
