from deap import creator, base, tools, algorithms
from numpy import *
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import math
import scipy
import xlrd
import time
import util
import myutil


# df=pd.read_parquet('dataset_pb.parquet')
# df=pd.read_csv('dataset_p.csv')
# print(df)
# row=df['Fitness']
# row=row.tolist()
# print(row)

mat_data = scipy.io.loadmat('requests/request.mat')  # 替换为您的MAT文件路径

# 获取数据矩阵
data_matrix = mat_data['request']  # 替换为您在MAT文件中的变量名

print(data_matrix)
print(data_matrix.shape)

new_request = 2*data_matrix
