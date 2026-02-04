import pandas as pd
import scipy
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import myutil
import random
from deap import creator, base, tools, algorithms
from Pso_p import PSO
from Constants import *
from datetime import datetime
from myTransformer import TransformerModel,LoRALayer,replace_with_lora_and_freeze

current_time = datetime.now().strftime("%Y%m%d_%H%M%S")

bandBase = []
twta_band_num = 1
band_limitation = 511
total_power_limitation = 2000
single_power_limitation = 100
BandCodes = np.ones(37)
bandInterval = 500


model_name = 'model/model_p_tuned_kll2_1_0.5_20250526.pth'

# 将自学习模型进行二阶段推理，一阶段模型输出适应度低的，保存二阶段推理数据，在finetune_p.py再微调

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

columns = ['Index', 'Fitness']

for i in range(37):
    columns.extend([f'Buffer_{i + 1}'])
for i in range(37):
    columns.extend([f'Traffic_demand_{i + 1}'])
for i in range(37):
    columns.extend([f'Power_{i + 1}'])
df = pd.DataFrame(columns=columns)


# print(df)

class Dataset_pb(Dataset):  # 数据集类
    def __init__(self, df):
        self.df = df
        self.buffers = df.loc[:, 'Buffer_1':'Buffer_37'].values
        self.demands = df.loc[:, 'Traffic_demand_1':'Traffic_demand_37'].values
        self.powers = df.loc[:, 'Power_1':'Power_37'].values / 100
        self.Traffic_demand = (self.buffers + self.demands) / 1000

    def __len__(self):
        return len(self.buffers)

    def __getitem__(self, idx):
        Traffic_demand = self.Traffic_demand[idx]
        power = self.powers[idx]
        power = np.array(power)
        return Traffic_demand, power


'''--------------------------------------------------------加载模型--------------------------------------------------------'''

model = torch.load(model_name, map_location=device, weights_only=False)

# print(model)

'''--------------------------------------------------------替换模型层为LoRA--------------------------------------------------------'''


# # 冻结模型的所有参数
# for param in model.parameters():
#     param.requires_grad = False
#
# # 允许训练LoRALayer的A和B
# for name, module in model.named_modules():
#     if isinstance(module, LoRALayer):
#         module.A.requires_grad = True
#         module.B.requires_grad = True
# print(model)
#
# for name, param in model.named_parameters():
#     if param.requires_grad:
#         print(name)

model=model.to(device)
'''--------------------------------------------------------定义启发式算法--------------------------------------------------------'''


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
    band = np.ones(37) * 500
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

'''---------------------------------------------------加载请求并推理--------------------------------------------------------'''
mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名

buffer = np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
Index = 0  # 记录更新数据集的索引
model_fitness_list = []
heuristic_algorithm_fitness_list = []
last_train_index = 0
model.eval()
for i in range(0, data_matrix.shape[1]):
# for i in range(0, 3):
    print('i', i)
    Traffic_demand = data_matrix[:, i]
    Traffic_demand = Traffic_demand + buffer
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    power = model(Traffic_demand / 1000)
    power = power[0].cpu().data.numpy() * 100
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for j in range(Nb):
            power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))
    # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
    #                                           bandBase=bandBase)
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    # band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    band = np.ones(37)*500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            Pu[j] = Traffic_demand[j] - Traffic_offer[j]
        else:
            Po[j] = Traffic_offer[j] - Traffic_demand[j]
    USC = sum(Pu)
    OPC = sum(Po)
    model_fitness = (USC + OPC) / sum(Traffic_demand)
    print('model_fitness:', model_fitness)
    model_fitness_list.append(model_fitness)

    '''------------------------------------------------二阶段启发式推理-----------------------------------------------------'''
    if model_fitness > 0.01:
    # if True:
        currentPower = power
        Pso = PSO(Nb, 200, bounds=(0, 100), iter=80)
        Pso.insert_particle(currentPower)
        Pso.insert_particle(np.zeros(Nb))
        # best_beampower, stage2_fitness = Pso.run(demo_func, 0.01)
        best_beampower, heuristic_algorithm_fitness = Pso.run_with_threading(demo_func, 0.01)
        best_beampower = np.array(best_beampower)

        # 如果PSO效果不好，用遗传算法继续
        if heuristic_algorithm_fitness > 0.02:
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
            for i in range (50):
                toolbox.register("individual_current", init_individual_current, creator.Individual)
            # toolbox.register("individual_current", init_individual_current, creator.Individual)
            toolbox.register("select", tools.selTournament, tournsize=3)
            toolbox.register("mate", tools.cxTwoPoint)
            toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)
            # 初始化种群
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
            if best_ind.fitness.values[0] < heuristic_algorithm_fitness:
                heuristic_algorithm_fitness = best_ind.fitness.values[0]
                best_beampower = best_ind[0:Nb]
                best_beampower = np.array(best_beampower)

        interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
                                                   bandBase=bandBase)
        reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=best_beampower, beamDistance=distance,
                                                       interFactor=interFactorx)
        bandx = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
        SINRx = myutil.calculateSINR(linkbudget, reInterferencex, best_beampower, N0, bandx)
        Traffic_offer = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
        # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
        print('heuristic_algorithm_fitness:', heuristic_algorithm_fitness)
        heuristic_algorithm_fitness_list.append(heuristic_algorithm_fitness)
        # 将Traffic_demand、buffer和best_beampower添加到字典中
        # for j in range(37):
        #     new_row[f'Traffic_demand_{j + 1}'] = Traffic_demand[j]
        #     new_row[f'Buffer_{j + 1}'] = buffer[j]
        #     new_row[f'Power_{j + 1}'] = best_beampower[j]
        # # 将新的行添加到df中
        # df.loc[len(df)] = new_row
        # Index += 1
        # df.to_csv('dataset_p_2024_12_30.csv', index=False)
        # df.to_parquet('dataset_p_2024_12_30.parquet', index=False)
    else:
        heuristic_algorithm_fitness_list.append(model_fitness)
    '''--------------------------------------推理结束，计算缓存--------------------------------------'''
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > 300:
                buffer[j] = buffer[j] - 300  # 缓冲数据过多，丢包
        else:
            buffer[j] = 0

    print('-------------------')
    # time.sleep(1)

plt.figure(figsize=(10, 6))
plt.plot(model_fitness_list, label='Model', linestyle='solid')
plt.plot(heuristic_algorithm_fitness_list, label='Heuristic algorithm', linestyle='dashdot')
plt.xlabel('Slot')
plt.ylabel('MR')
plt.legend(loc='upper right')
plt.grid(True)
plt.savefig(f'./images/fitness/自学习模型_原始请求.png', dpi=300)# 保存图像到文件
plt.show()

mean_stage1_fitness = np.mean(model_fitness_list)
mean_stage2_fitness = np.mean(heuristic_algorithm_fitness_list)

file_name = f'./images/fitness/自学习模型平均原始请求.txt'
with open(file_name, 'w') as f:
    f.write(f"Mean Stage 1 Fitness: {mean_stage1_fitness}\n")
    f.write(f"Mean Stage 2 Fitness: {mean_stage2_fitness}\n")


np.savetxt('./images/fitness/lists/自学习模型推理_原始请求.txt', model_fitness_list, delimiter=',')
np.savetxt('./images/fitness/lists/自学习模型启发式算法_原始请求.txt', heuristic_algorithm_fitness_list, delimiter=',')


'''---------------------------------------------------加载请求并推理--------------------------------------------------------'''

mat_data = scipy.io.loadmat('requests/request_240_1_0.3.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240_1_0.3']  # 替换为您在MAT文件中的变量名

buffer = np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
Index = 0  # 记录更新数据集的索引
model_fitness_list = []
heuristic_algorithm_fitness_list = []
last_train_index = 0
model.eval()
for i in range(0, data_matrix.shape[1]):
# for i in range(0, 3):
    print('i', i)
    Traffic_demand = data_matrix[:, i]
    Traffic_demand = Traffic_demand + buffer
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    power = model(Traffic_demand / 1000)
    power = power[0].cpu().data.numpy() * 100
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for j in range(Nb):
            power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))
    # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
    #                                           bandBase=bandBase)
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    # band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    band = np.ones(37)*500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            Pu[j] = Traffic_demand[j] - Traffic_offer[j]
        else:
            Po[j] = Traffic_offer[j] - Traffic_demand[j]
    USC = sum(Pu)
    OPC = sum(Po)
    model_fitness = (USC + OPC) / sum(Traffic_demand)
    print('model_fitness:', model_fitness)
    model_fitness_list.append(model_fitness)

    '''------------------------------------------------二阶段启发式推理-----------------------------------------------------'''
    if model_fitness > 0.01:
    # if True:
        currentPower = power
        Pso = PSO(Nb, 200, bounds=(0, 100), iter=80)
        Pso.insert_particle(currentPower)
        Pso.insert_particle(np.zeros(Nb))
        # best_beampower, stage2_fitness = Pso.run(demo_func, 0.01)
        best_beampower, heuristic_algorithm_fitness = Pso.run_with_threading(demo_func, 0.01)
        best_beampower = np.array(best_beampower)

        # 如果PSO效果不好，用遗传算法继续
        if heuristic_algorithm_fitness > 0.02:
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
            for i in range (50):
                toolbox.register("individual_current", init_individual_current, creator.Individual)
            # toolbox.register("individual_current", init_individual_current, creator.Individual)
            toolbox.register("select", tools.selTournament, tournsize=3)
            toolbox.register("mate", tools.cxTwoPoint)
            toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)
            # 初始化种群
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
            if best_ind.fitness.values[0] < heuristic_algorithm_fitness:
                heuristic_algorithm_fitness = best_ind.fitness.values[0]
                best_beampower = best_ind[0:Nb]
                best_beampower = np.array(best_beampower)

        interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
                                                   bandBase=bandBase)
        reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=best_beampower, beamDistance=distance,
                                                       interFactor=interFactorx)
        bandx = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
        SINRx = myutil.calculateSINR(linkbudget, reInterferencex, best_beampower, N0, bandx)
        Traffic_offer = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
        # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
        print('heuristic_algorithm_fitness:', heuristic_algorithm_fitness)
        heuristic_algorithm_fitness_list.append(heuristic_algorithm_fitness)
        # 将Traffic_demand、buffer和best_beampower添加到字典中
        # for j in range(37):
        #     new_row[f'Traffic_demand_{j + 1}'] = Traffic_demand[j]
        #     new_row[f'Buffer_{j + 1}'] = buffer[j]
        #     new_row[f'Power_{j + 1}'] = best_beampower[j]
        # # 将新的行添加到df中
        # df.loc[len(df)] = new_row
        # Index += 1
        # df.to_csv('dataset_p_2024_12_30.csv', index=False)
        # df.to_parquet('dataset_p_2024_12_30.parquet', index=False)
    else:
        heuristic_algorithm_fitness_list.append(model_fitness)
    '''--------------------------------------推理结束，计算缓存--------------------------------------'''
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > 300:
                buffer[j] = buffer[j] - 300  # 缓冲数据过多，丢包
        else:
            buffer[j] = 0

    print('-------------------')
    # time.sleep(1)

plt.figure(figsize=(10, 6))
plt.plot(model_fitness_list, label='Model', linestyle='solid')
plt.plot(heuristic_algorithm_fitness_list, label='Heuristic algorithm', linestyle='dashdot')
plt.xlabel('Slot')
plt.ylabel('MR')
plt.legend(loc='upper right')
plt.grid(True)
plt.savefig(f'./images/fitness/自学习模型_1_0.3请求.png', dpi=300)# 保存图像到文件
plt.show()

mean_stage1_fitness = np.mean(model_fitness_list)
mean_stage2_fitness = np.mean(heuristic_algorithm_fitness_list)

file_name = f'./images/fitness/自学习模型平均_1_0.3请求.txt'
with open(file_name, 'w') as f:
    f.write(f"Mean Stage 1 Fitness: {mean_stage1_fitness}\n")
    f.write(f"Mean Stage 2 Fitness: {mean_stage2_fitness}\n")


np.savetxt('./images/fitness/lists/自学习模型推理_1_0.3请求.txt', model_fitness_list, delimiter=',')
np.savetxt('./images/fitness/lists/自学习模型启发式算法_1_0.3请求.txt', heuristic_algorithm_fitness_list, delimiter=',')


'''---------------------------------------------------加载请求并推理--------------------------------------------------------'''

mat_data = scipy.io.loadmat('requests/request_240_1_0.5.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request_240_1_0.5']  # 替换为您在MAT文件中的变量名

buffer = np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
Index = 0  # 记录更新数据集的索引
model_fitness_list = []
heuristic_algorithm_fitness_list = []
last_train_index = 0
model.eval()
for i in range(0, data_matrix.shape[1]):
# for i in range(0, 3):
    print('i', i)
    Traffic_demand = data_matrix[:, i]
    Traffic_demand = Traffic_demand + buffer
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    power = model(Traffic_demand / 1000)
    power = power[0].cpu().data.numpy() * 100
    for j in range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for j in range(Nb):
            power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))
    # interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
    #                                           bandBase=bandBase)
    interFactor = np.ones((Nb, Nb))
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    # band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    band = np.ones(37)*500
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
    Pu = np.zeros(Nb)
    Po = np.zeros(Nb)
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            Pu[j] = Traffic_demand[j] - Traffic_offer[j]
        else:
            Po[j] = Traffic_offer[j] - Traffic_demand[j]
    USC = sum(Pu)
    OPC = sum(Po)
    model_fitness = (USC + OPC) / sum(Traffic_demand)
    print('model_fitness:', model_fitness)
    model_fitness_list.append(model_fitness)

    '''------------------------------------------------二阶段启发式推理-----------------------------------------------------'''
    if model_fitness > 0.01:
    # if True:
        currentPower = power
        Pso = PSO(Nb, 200, bounds=(0, 100), iter=80)
        Pso.insert_particle(currentPower)
        Pso.insert_particle(np.zeros(Nb))
        # best_beampower, stage2_fitness = Pso.run(demo_func, 0.01)
        best_beampower, heuristic_algorithm_fitness = Pso.run_with_threading(demo_func, 0.01)
        best_beampower = np.array(best_beampower)

        # 如果PSO效果不好，用遗传算法继续
        if heuristic_algorithm_fitness > 0.02:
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
            for i in range (50):
                toolbox.register("individual_current", init_individual_current, creator.Individual)
            # toolbox.register("individual_current", init_individual_current, creator.Individual)
            toolbox.register("select", tools.selTournament, tournsize=3)
            toolbox.register("mate", tools.cxTwoPoint)
            toolbox.register("mutate", tools.mutUniformInt, low=0, up=single_power_limitation, indpb=0.05)
            # 初始化种群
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
            if best_ind.fitness.values[0] < heuristic_algorithm_fitness:
                heuristic_algorithm_fitness = best_ind.fitness.values[0]
                best_beampower = best_ind[0:Nb]
                best_beampower = np.array(best_beampower)

        interFactorx = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
                                                   bandBase=bandBase)
        reInterferencex = myutil.calculateInterference(beamQt=Nb, beamPower=best_beampower, beamDistance=distance,
                                                       interFactor=interFactorx)
        bandx = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=500)
        SINRx = myutil.calculateSINR(linkbudget, reInterferencex, best_beampower, N0, bandx)
        Traffic_offer = myutil.capacityOffer(SINRx, bandx) / (10 ** 6)
        # DrawDemandAndOffer(Traffic_demand, Traffic_offer)
        print('heuristic_algorithm_fitness:', heuristic_algorithm_fitness)
        heuristic_algorithm_fitness_list.append(heuristic_algorithm_fitness)
        # 将Traffic_demand、buffer和best_beampower添加到字典中
        # for j in range(37):
        #     new_row[f'Traffic_demand_{j + 1}'] = Traffic_demand[j]
        #     new_row[f'Buffer_{j + 1}'] = buffer[j]
        #     new_row[f'Power_{j + 1}'] = best_beampower[j]
        # # 将新的行添加到df中
        # df.loc[len(df)] = new_row
        # Index += 1
        # df.to_csv('dataset_p_2024_12_30.csv', index=False)
        # df.to_parquet('dataset_p_2024_12_30.parquet', index=False)
    else:
        heuristic_algorithm_fitness_list.append(model_fitness)
    '''--------------------------------------推理结束，计算缓存--------------------------------------'''
    for j in range(37):
        if (Traffic_demand[j] > Traffic_offer[j]):
            buffer[j] = Traffic_demand[j] - Traffic_offer[j]
            if buffer[j] > 300:
                buffer[j] = buffer[j] - 300  # 缓冲数据过多，丢包
        else:
            buffer[j] = 0

    print('-------------------')
    # time.sleep(1)

plt.figure(figsize=(10, 6))
plt.plot(model_fitness_list, label='Model', linestyle='solid')
plt.plot(heuristic_algorithm_fitness_list, label='Heuristic algorithm', linestyle='dashdot')
plt.xlabel('Slot')
plt.ylabel('MR')
plt.legend(loc='upper right')
plt.grid(True)
plt.savefig(f'./images/fitness/自学习模型_1_0.5请求.png', dpi=300)# 保存图像到文件
plt.show()

mean_stage1_fitness = np.mean(model_fitness_list)
mean_stage2_fitness = np.mean(heuristic_algorithm_fitness_list)

file_name = f'./images/fitness/自学习模型平均_1_0.5请求.txt'
with open(file_name, 'w') as f:
    f.write(f"Mean Stage 1 Fitness: {mean_stage1_fitness}\n")
    f.write(f"Mean Stage 2 Fitness: {mean_stage2_fitness}\n")


np.savetxt('./images/fitness/lists/自学习模型推理_1_0.5请求.txt', model_fitness_list, delimiter=',')
np.savetxt('./images/fitness/lists/自学习模型启发式算法_1_0.5请求.txt', heuristic_algorithm_fitness_list, delimiter=',')