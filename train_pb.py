import time

import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import myutil
from sklearn.model_selection import train_test_split
import math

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

# starttime = time.time()
bandBase=[1]
twta_band_num=3
band_limitation= 7
total_power_limitation= 2000
single_power_limitation= 100
bandInterval=125


batch_size = 64
num_workers = 0  # 对于Windows用户，这里应设置为0，否则会出现多线程错误
lr = 1e-4
epochs = 100

mat_data = scipy.io.loadmat('requests/request.mat')  # 替换为您的MAT文件路径
# 获取数据矩阵
data_matrix = mat_data['request']  # 替换为您在MAT文件中的变量名
Buffer=np.zeros(37)
beamPos = myutil.beamLocation(350, 3)
distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

df = pd.read_csv('data/dataset_pb_3twta.csv')
train_df, test_df = train_test_split(df, test_size=0.2)
print('train_df:',train_df)
print('test_df:',test_df)

class Dataset_pb(Dataset):
    def __init__(self, df):
        self.df = df
        self.buffers = df.loc[:,'Buffer_1':'Buffer_37'].values
        self.demands = df.loc[:,'Traffic_demand_1':'Traffic_demand_37'].values
        self.bands = df.loc[:,'Band_1':'Band_37'].values
        self.powers = df.loc[:,'Power_1':'Power_37'].values/100
        self.Traffic_demand = (self.buffers+self.demands)/1000
    def __len__(self):
        return len(self.buffers)

    def __getitem__(self, idx):
        Traffic_demand = self.Traffic_demand[idx]
        band = self.bands[idx]
        band_binary = []
        for i in range(37):
            band_temp=myutil.toBinaryList(band[i])
            band_temp.extend([0] * (twta_band_num - len(band_temp)))
            band_binary=band_binary+band_temp
            # band_binary.extend(band_temp)
        band_binary = np.array(band_binary)
        power = self.powers[idx]
        power = np.array(power)
        # band = band /7
        # return Traffic_demand, band, power
        return Traffic_demand, band_binary, power

train_dataset = Dataset_pb(train_df)
test_dataset = Dataset_pb(test_df)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

'''---------------------------------------------------级联模型------------------------------------------------'''
#
class Band_Model(nn.Module):
    def __init__(self):
        super(Band_Model, self).__init__()
        self.band_branch = nn.Sequential(
            nn.Linear(37, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(1024, 4, dim_feedforward=2048, dropout=0.1, activation='relu'),
                num_layers=4),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 111),
            nn.Sigmoid()
        )

    def forward(self, x, is_inference=False):
        band_binary = self.band_branch(x)
        if is_inference:
            band_binary = torch.round(band_binary)
        return band_binary
#
# Band_model = Band_Model()
# Band_model.to(device)
# print(Band_model)
#
# # 定义损失函数
# criterion1 = nn.MSELoss()
# # 定义优化器
# optimizer1 = torch.optim.Adam(Band_model.parameters(), lr=lr)  # 这里使用Adam优化器，您可以选择其他的优化器
# for epoch in range(epochs):
#     Band_model.train()  # 设置模型为训练模式
#     train_loss = 0
#     for Traffic_demand, band_binary, power in train_loader:
#         Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#         band_binary = band_binary.float().to(device)  # 转换为Float类型
#         # 前向传播
#         outputs = Band_model(Traffic_demand)
#         # 计算损失
#         loss = criterion1(outputs, band_binary)
#
#         # 反向传播和优化
#         optimizer1.zero_grad()
#         loss.backward()
#         optimizer1.step()
#         train_loss += loss.item()
#
#     # 计算平均训练损失
#     train_loss = train_loss / len(train_loader)
#     print(f'Epoch {epoch+1}, Train Loss: {train_loss}')
#
#     Band_model.eval()  # 设置模型为评估模式
#     with torch.no_grad():  # 在评估模式下，不计算梯度
#         test_loss = 0
#         for Traffic_demand, band_binary, power in test_loader:
#             Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#             band_binary = band_binary.float().to(device)  # 转换为Float类型
#             # 前向传播
#             outputs = Band_model(Traffic_demand, is_inference=True)
#             # 计算损失
#             loss = criterion1(outputs,band_binary )
#             test_loss += loss.item()
#         # 计算平均测试损失
#         test_loss = test_loss / len(test_loader)
#         print(f'Epoch {epoch+1}, Test Loss: {test_loss}')
#
# torch.save(Band_model,'Band_model.pth')
#
#
class Power_Model(nn.Module):
    def __init__(self):
        super(Power_Model, self).__init__()
        self.common = nn.Sequential(
            nn.Linear(148, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(1024, 4, dim_feedforward=2048, dropout=0.1, activation='relu'),
                num_layers=4),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 37)
        )
    def forward(self, x):
        power = self.common(x)
        return power

Power_model = Power_Model()
Power_model.to(device)
print(Power_model)
#
# # 定义损失函数
# criterion2 = nn.MSELoss()
# # 定义优化器
# optimizer2 = torch.optim.Adam(Band_model.parameters(), lr=lr)  # 这里使用Adam优化器，您可以选择其他的优化器
# for epoch in range(epochs):
#     Power_model.train()  # 设置模型为训练模式
#     train_loss = 0
#     for Traffic_demand, band_binary, power in train_loader:
#         Inputs = np.concatenate((Traffic_demand,band_binary),axis=1)
#         # Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#         # band_binary = band_binary.float().to(device)  # 转换为Float类型
#         Inputs = torch.tensor(Inputs).float().to(device)
#         power = power.float().to(device)  # 转换为Float类型
#         # 前向传播
#         outputs = Power_model(Inputs)
#         # 计算损失
#         loss = criterion2(outputs, power)
#
#         # 反向传播和优化
#         optimizer2.zero_grad()
#         loss.backward()
#         optimizer2.step()
#         train_loss += loss.item()
#
#     # 计算平均训练损失
#     train_loss = train_loss / len(train_loader)
#     print(f'Epoch {epoch+1}, Train Loss: {train_loss}')
#
#     Power_model.eval()  # 设置模型为评估模式
#     with torch.no_grad():  # 在评估模式下，不计算梯度
#         test_loss = 0
#         for Traffic_demand, band_binary, power in test_loader:
#             Inputs = np.concatenate((Traffic_demand, band_binary), axis=1)
#             # Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#             # band_binary = band_binary.float().to(device)  # 转换为Float类型
#             Inputs = torch.tensor(Inputs).float().to(device)
#             power = power.float().to(device)  # 转换为Float类型
#             # 前向传播
#             outputs = Power_model(Inputs)
#             # 计算损失
#             loss = criterion2(outputs,power)
#             test_loss += loss.item()
#         # 计算平均测试损失
#         test_loss = test_loss / len(test_loader)
#         print(f'Epoch {epoch+1}, Test Loss: {test_loss}')
#
# torch.save(Power_model,'Power_model.pth')

Band_model = torch.load('Band_model.pth', map_location=torch.device('cpu'))
Band_model.to(device)
Band_model.eval()

Power_model = torch.load('Power_model.pth', map_location=torch.device('cpu'))
Power_model.to(device)
Power_model.eval()

for i in range(240):
    row = df.loc[i]
    Traffic_demand = (2*data_matrix[:,i]+Buffer)/1000
    # Traffic_demand = row.loc['Traffic_demand_1':'Traffic_demand_37'].values/1000
    Traffic_demand = Traffic_demand[np.newaxis, :]
    Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
    print('Traffic_demand:',Traffic_demand)
    band_binary = Band_model(Traffic_demand, is_inference=True)[0]
    print('band_binary:',band_binary)
    Inputs = np.concatenate((Traffic_demand.cpu().data.numpy(), band_binary.cpu().data.numpy()[np.newaxis, :]), axis=1)
    Inputs = torch.tensor(Inputs).float().to(device)
    power = Power_model(Inputs)
    band_binary = band_binary.cpu().data.numpy()
    power = power[0].cpu().data.numpy()*100
    for j in  range(Nb):
        if power[j] > single_power_limitation:
            power[j] = single_power_limitation
        if power[j] <= 0:
            power[j] = 1
    if sum(power[0:Nb]) > total_power_limitation:
        for j in range (Nb):
            power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))
    print('power:',power)
    reshaped_band_binary = band_binary.reshape(-1, twta_band_num)
    print('reshaped_band_binary:', reshaped_band_binary)
    BandCodes = []
    for i in range(37):
        BandCodes.append(myutil.toDecimal(reshaped_band_binary[i]))
    # BandCodes = bands[0]
    print('BandCodes:', BandCodes)
    interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
                                               bandBase=bandBase)
    reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
                                                  interFactor=interFactor)
    band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
    print('band:', band)
    SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
    Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
    Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
    print('Traffic_demand:', Traffic_demand)
    for j in range(Nb):
        if (Traffic_demand[j] > Traffic_offer[j]):
             Buffer[j] = Traffic_demand[j] - Traffic_offer[j]
        else:
            Buffer[j] = 0
    myutil.DrawDemandAndOffer(Traffic_demand*1000, Traffic_offer)
    print('-------------------')
    time.sleep(2)

'''---------------------------------------------------原多任务模型------------------------------------------------'''
# class Model(nn.Module):
#     def __init__(self):
#         super(Model, self).__init__()
#         self.common = nn.Sequential(
#             nn.Linear(37, 512),
#             nn.ReLU(),
#             nn.Linear(512, 1024),
#             nn.LayerNorm(1024),
#             nn.ReLU(),
#             nn.TransformerEncoder(
#                 encoder_layer=nn.TransformerEncoderLayer(1024, 8, dim_feedforward=2048, dropout=0.1, activation='relu'),
#                 num_layers=6),
#             nn.Linear(1024, 1024),
#             nn.ReLU(),
#         )
#
#         self.band_branch = nn.Sequential(
#             nn.TransformerEncoder(
#                 encoder_layer=nn.TransformerEncoderLayer(1024, 8, dim_feedforward=2048, dropout=0.1, activation='relu'),
#                 num_layers=2),
#             nn.Linear(1024, 512),
#             nn.ReLU(),
#             nn.Linear(512, 111),
#             nn.Sigmoid()
#         )
#
#         self.power_branch = nn.Sequential(
#             nn.TransformerEncoder(
#                 encoder_layer=nn.TransformerEncoderLayer(1024, 8, dim_feedforward=2048, dropout=0.1, activation='relu'),
#                 num_layers=2),
#             nn.Linear(1024, 512),
#             nn.ReLU(),
#             nn.Linear(512, 37)
#         )
#
#     def forward(self, x,is_inference=False):
#         x = self.common(x)
#         band_binary = self.band_branch(x)
#         power = self.power_branch(x)
#         if is_inference:
#             band_binary = torch.round(band_binary)
#         return band_binary, power
#
# model = Model()
# model.to(device)
# print(model)
# print('device:',device)
#
# # 定义损失函数
# criterion1 = nn.MSELoss()
# criterion2 = nn.MSELoss()
# # 定义优化器
# optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 这里使用Adam优化器，您可以选择其他的优化器
#
# for epoch in range(epochs):
#     model.train()  # 设置模型为训练模式
#     train_loss = 0
#     for Traffic_demand, band_binary, power in train_loader:
#         Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#         band_binary = band_binary.float().to(device)  # 转换为Float类型
#         power = power.float().to(device)  # 转换为Float类型
#
#         # 前向传播
#         outputs1, outputs2 = model(Traffic_demand)
#
#         # 计算损失
#         loss1 = criterion1(outputs1, band_binary)
#         loss2 = criterion2(outputs2, power)
#         loss = loss1 + loss2
#
#         # 反向传播和优化
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#
#         train_loss += loss.item()
#
#     # 计算平均训练损失
#     train_loss = train_loss / len(train_loader)
#     print(f'Epoch {epoch+1}, Train Loss: {train_loss}')
#
#     model.eval()  # 设置模型为评估模式
#     with torch.no_grad():  # 在评估模式下，不计算梯度
#         test_loss = 0
#         for Traffic_demand, band_binary, power in test_loader:
#             Traffic_demand = Traffic_demand.float().to(device)  # 转换为Float类型
#             band_binary = band_binary.float().to(device)  # 转换为Float类型
#             power = power.float().to(device)  # 转换为Float类型
#
#             # 前向传播
#             outputs1, outputs2 = model(Traffic_demand, is_inference=True)
#
#             # 计算损失
#             loss1 = criterion1(outputs1, band_binary)
#             loss2 = criterion2(outputs2, power)
#             loss = loss1 + loss2
#
#             test_loss += loss.item()
#
#         # 计算平均测试损失
#         test_loss = test_loss / len(test_loader)
#         print(f'Epoch {epoch+1}, Test Loss: {test_loss}')
#
# torch.save(model,'model_pb.pth')
#
#
# model = torch.load('model_pb.pth', map_location=torch.device('cpu'))
# model.eval()
#
# for i in range(240):
#     row = df.loc[i]
#     Traffic_demand = (2*data_matrix[:,i]+Buffer)/1000
#     # Traffic_demand = row.loc['Traffic_demand_1':'Traffic_demand_37'].values/1000
#     Traffic_demand = Traffic_demand[np.newaxis, :]
#     Traffic_demand = torch.tensor(Traffic_demand).float().to(device)
#     band_binary, power = model(Traffic_demand, is_inference=True)
#     # bands, power = model(Traffic_demand, is_inference=True)
#     # bands = band.cpu().data.numpy()*7
#     band_binary = band_binary.cpu().data.numpy()
#     power = power[0].cpu().data.numpy()*100
#     for j in range(Nb):
#         if power[j] > single_power_limitation:
#             power[j] = single_power_limitation
#         if power[j] <= 0:
#             power[j] = 1
#     if sum(power[0:Nb]) > total_power_limitation:
#         for i in range (Nb):
#             power[j] = math.floor(power[j] * total_power_limitation / sum(power[0:Nb]))
#     print('power:',power)
#     reshaped_band_binary = band_binary.reshape(-1, twta_band_num)
#     print('reshaped_band_binary:', reshaped_band_binary)
#     BandCodes = []
#     for i in range(37):
#         BandCodes.append(myutil.toDecimal(reshaped_band_binary[i]))
#     # BandCodes = bands[0]
#     print('BandCodes:', BandCodes)
#     interFactor = myutil.calculateInterFactor(beamQt=Nb, bandCodes=BandCodes, twta_band_num=twta_band_num,
#                                                bandBase=bandBase)
#     reInterference = myutil.calculateInterference(beamQt=Nb, beamPower=power, beamDistance=distance,
#                                                    interFactor=interFactor)
#     band = myutil.getBand(BandCodes, twta_band_num=twta_band_num, bandBase=bandBase, bandInterval=bandInterval)
#     print('band:', band)
#     SINR = myutil.calculateSINR(linkbudget, reInterference, power, N0, band)
#     Traffic_offer = myutil.capacityOffer(SINR, band) / (10 ** 6)
#     Traffic_demand = Traffic_demand.cpu().data.numpy()[0]
#     for j in range(Nb):
#         if (Traffic_demand[j] > Traffic_offer[j]):
#             Buffer[j] = Traffic_demand[j] - Traffic_offer[j]
#         else:
#             Buffer[j] = 0
#     myutil.DrawDemandAndOffer(Traffic_demand*1000, Traffic_offer)
#     print('-------------------')
#     time.sleep(2)
