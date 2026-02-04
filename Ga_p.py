import time
import myutil
import scipy.io
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import math
import random
import matplotlib.pyplot as plt
from deap import creator, base, tools, algorithms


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

BandCodes=np.ones(37)
bandBase=[]
twta_band_num=1
band_limitation= 1
total_power_limitation= 2000
single_power_limitation= 100
max_buffer = 0
curBand = 700


if __name__ == "__main__":
    mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
    # 获取数据矩阵
    data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
    buffer = np.zeros(37)
    beamPos = myutil.beamLocation(350, 3)
    distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
    Index = 0  # 记录更新数据集的索引

    fitness_list = []
    interFactor = np.ones((Nb, Nb))
    band = np.ones(37) * curBand
    for i in range(0, data_matrix.shape[1]):
        print('i', i)
        Traffic_demand = data_matrix[:, i]
        Traffic_demand = Traffic_demand + buffer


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
            # interFactor = np.ones((Nb, Nb))
            reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=beampower, beamDistance=distance,
                                                          interFactor=interFactor)
            # band = myutil.getBand(bandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
            # band = np.ones(37) * 500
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

        toolbox.register("individual", init_individual, creator.Individual, size=Nb, pmin=0,
                             pmax=myutil.getMin(single_power_limitation, sum(Traffic_demand) / 500))
        toolbox.register("population", init_population, list, toolbox.individual)

        toolbox.register("select", tools.selTournament, tournsize=3)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)

        # 初始化种群
        pop = toolbox.population(n=500)

        # 定义统计函数
        stats = tools.Statistics(key=lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("std", np.std)
        stats.register("min", np.min)
        stats.register("max", np.max)

        # 运行遗传算法
        pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.9, mutpb=0.1, ngen=100, stats=stats, verbose=True)

        # 打印最优解
        best_ind = tools.selBest(pop, 1)[0]
        # print("Best individual is %s, %s" % (best_ind, best_ind.fitness.values))
        best_beampower = best_ind[0:Nb]
        fitness = best_ind.fitness.values[0]
        fitness_list.append(fitness)
        reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=best_beampower, beamDistance=distance,
                                                      interFactor=interFactor)
        SINR = myutil.calculateSINR(linkbudget, reInterference, best_beampower, N0, band)
        Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)

        for j in range(37):
            if (Traffic_demand[j] > Traffic_offer[j]):
                buffer[j] = Traffic_demand[j] - Traffic_offer[j]
                if buffer[j] > max_buffer:
                    buffer[j] = 0  # 缓冲数据过多，丢包
            else:
                buffer[j] = 0


    mean_fitness = np.mean(fitness_list)
    with open('./images/fitness/GA_mean_fitness_700_原始.txt', 'w') as f:
        f.write(f"{mean_fitness}")
    print(f"Mean of Pretrained Fitness: {mean_fitness}")
    np.savetxt("./images/fitness/lists/GA_fitness_list_700_原始.txt", fitness_list, delimiter=',')

    plt.figure(figsize=(10, 6))
    plt.plot(fitness_list, label='GA', linestyle='solid')
    plt.xlabel('Slot')
    plt.ylabel('MR')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.show()