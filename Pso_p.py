import threading
import myutil
import scipy.io
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import math
import random
import matplotlib.pyplot as plt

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


class Particle:
    def __init__(self, dim, pmin, pmax, smin, smax):
        self.position = np.random.uniform(pmin, pmax, dim)  # 粒子的位置
        self.velocity = np.random.uniform(smin, smax, dim)  # 粒子的速度
        self.best_position = np.copy(self.position)  # 粒子的最佳位置
        self.fitness = float('inf')  # 粒子的适应度
        self.best_fitness = float('inf')  # 粒子的最佳适应度

    def update_velocity(self, gbest_position, w=0.5, c1=1, c2=1, vmax=10):
        r1 = np.random.random(self.position.shape)
        r2 = np.random.random(self.position.shape)
        cognitive_velocity = c1 * r1 * (self.best_position - self.position)
        social_velocity = c2 * r2 * (gbest_position - self.position)
        self.velocity = w * self.velocity + cognitive_velocity + social_velocity
        # 添加速度限制
        self.velocity = np.maximum(self.velocity, -vmax)
        self.velocity = np.minimum(self.velocity, vmax)

    def update_position(self, bounds):
        self.position = self.position + self.velocity
        self.position = np.maximum(self.position, bounds[0])
        self.position = np.minimum(self.position, bounds[1])
        self.position_limit()

    def position_limit(self):
        self.position = np.clip(self.position, 0, single_power_limitation)
        if np.sum(self.position) > total_power_limitation:
            self.position = self.position * total_power_limitation / np.sum(self.position)
        return self.position



class PSO:
    def __init__(self, dim, size, bounds, iter):
        self.dim = Nb
        self.size = size
        self.bounds = bounds
        self.iter = iter
        self.gbest_fitness = float('inf')
        self.gbest_position = [0]*dim
        self.swarm = [Particle(Nb, bounds[0], bounds[1], -1, 1) for _ in range(size)]
        self.lock = threading.Lock()

    def insert_particle(self, preset_position):
        new_particle = Particle(dim=len(preset_position), pmin=min(preset_position), pmax=max(preset_position), smin=-1, smax=1)
        new_particle.position = preset_position
        self.size += 1
        self.swarm.append(new_particle)

    def calculate_average_fitness(self):
        total_fitness = sum(particle.best_fitness for particle in self.swarm)
        return total_fitness / self.size

    def mutate_particles(self, num, pmin, pmax):
        # 随机选择num个粒子
        selected_particles = random.sample(self.swarm, num)
        for particle in selected_particles:
            # 改变粒子的位置
            particle.position = np.random.uniform(pmin, pmax, self.dim)

    def run(self, fitness_func,doneFlag=None):
        for i in range(self.iter):
            for particle in self.swarm:
                fitness = fitness_func(particle.position)
                if fitness < particle.best_fitness:
                    particle.best_fitness = fitness
                    particle.best_position = list(particle.position)
                if fitness < self.gbest_fitness:
                    self.gbest_fitness = fitness
                    self.gbest_position = list(particle.position)
            for particle in self.swarm:
                particle.update_velocity(self.gbest_position)
                particle.update_position(self.bounds)
            # 打印每一代的最优个体和历史最优个体
            avg_fitness = self.calculate_average_fitness()
            print(f'Generation {i + 1}:')
            # print(f'Best position in current generation: {self.gbest_position}')
            # print(f'Best fitness in current generation: {min(particle.best_fitness for particle in self.swarm)}')
            print(f'Best fitness so far: {self.gbest_fitness}')
            # print(f'Average fitness in current generation: {avg_fitness}')  # 打印当前迭代的平均适应度
            if avg_fitness - self.gbest_fitness < 1e-4:         #粒子收敛时，停止迭代
                break
            if doneFlag is not None:
                if self.gbest_fitness < doneFlag:
                    break
        return self.gbest_position, self.gbest_fitness

    def run_with_threading(self, fitness_func, doneFlag=None, max_workers=4):
        """ 新增的run方法，使用线程池加速计算 """
        with ThreadPoolExecutor(max_workers=max_workers) as executor:  # 使用线程池并行计算
            for i in range(self.iter):
                futures = []
                for particle in self.swarm:
                    futures.append(executor.submit(self.evaluate_particle, particle, fitness_func))

                # 等待所有线程完成
                for future in futures:
                    future.result()

                # 更新粒子的位置和速度
                futures = []
                for particle in self.swarm:
                    futures.append(executor.submit(self.update_particle, particle))

                # 等待所有线程完成
                for future in futures:
                    future.result()

                # 打印每一代的最优个体和历史最优个体
                avg_fitness = self.calculate_average_fitness()
                print(f'Generation {i + 1}:')
                print(f'Best fitness so far: {self.gbest_fitness}')
                if avg_fitness - self.gbest_fitness < 1e-4:  # 粒子收敛时，停止迭代
                    break
                if doneFlag is not None:
                    if self.gbest_fitness < doneFlag:
                        break

        return self.gbest_position, self.gbest_fitness

    def update_particle(self, particle):
        """ 更新粒子的位置和速度 """
        particle.update_velocity(self.gbest_position)
        particle.update_position(self.bounds)

    def evaluate_particle(self, particle, fitness_func):
        """ 评估粒子并更新其适应度 """
        particle.fitness = fitness_func(particle.position)

        if particle.fitness < particle.best_fitness:
            particle.best_fitness = particle.fitness
            particle.best_position = np.copy(particle.position)

        with self.lock:
            if particle.fitness < self.gbest_fitness:
                self.gbest_fitness = particle.fitness
                self.gbest_position = np.copy(particle.position)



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


        Pso = PSO(Nb, 500, bounds=(0, 100), iter=100)
        best_beampower, heuristic_algorithm_fitness = Pso.run_with_threading(demo_func, 0.01)
        best_beampower = np.array(best_beampower)
        fitness_list.append(heuristic_algorithm_fitness)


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
    with open('./images/fitness/PSO_mean_fitness_700_原始.txt', 'w') as f:
        f.write(f"{mean_fitness}")
    print(f"Mean of Pretrained Fitness: {mean_fitness}")
    np.savetxt("./images/fitness/lists/PSO_fitness_list_700_原始.txt", fitness_list, delimiter=',')

    plt.figure(figsize=(10, 6))
    plt.plot(fitness_list, label='PSO', linestyle='solid')
    plt.xlabel('Slot')
    plt.ylabel('MR')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.show()