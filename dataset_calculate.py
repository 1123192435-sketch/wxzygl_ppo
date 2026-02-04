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
from myutil import DrawDemandAndOffer
from Constants import *
from torchinfo import summary

seed = 42
np.random.seed(seed)  # 设置 NumPy 的随机种子
torch.manual_seed(seed)  # 设置 PyTorch 的随机种子
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)  # 设置 GPU 的随机种子
    torch.cuda.manual_seed_all(seed)  # 如果有多个 GPU，设置所有 GPU 的随机种子

bandBase = []
twta_band_num = 1
band_limitation = 511
total_power_limitation = 2000
single_power_limitation = 100
BandCodes = np.ones(37)
bandInterval = 500

batch_size = 32  # DT通常使用较小的batch size
num_workers = 0  # 对于Windows用户，这里应设置为0，否则会出现多线程错误
lr = 1e-4
epochs = 100
episode_length = 20  # 每个episode的长度，即k值

# mat_data = scipy.io.loadmat('requests/request_240.mat')  # 替换为您的MAT文件路径
# # 获取数据矩阵
# data_matrix = mat_data['request_240']  # 替换为您在MAT文件中的变量名
# beamPos = myutil.beamLocation(350, 3)
# distance = myutil.beamDis(beamPos=beamPos, beamQt=Nb)
#
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print(device)

# 训练和测试集
df = pd.read_csv('data/dataset_p_train_2025_01_02.csv')
df = df.head(240)
df['Reward'] = 1.0 - df['Fitness']
df['Return_to_go'] = 0.0
for i in range(len(df)):
    df.loc[i, 'Return_to_go'] = df['Reward'].iloc[i:].sum()

df.to_csv('data/dataset_p_240.csv', index=False)
print( df)