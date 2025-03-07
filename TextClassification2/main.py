import csv
import random
import torch

from comparison_plot_batch import NN_embedding_plot
from feature_batch import Random_embedding, Glove_embedding

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'true'

# print(torch.cuda.is_available())

with open('train.tsv') as f:
    tsvreader = csv.reader(f, delimiter='\t')
    temp = list(tsvreader)

with open('glove.6B.50d.txt', 'rb') as f:
    lines = f.readlines()

# 用GloVe创建词典
trained_dict = dict()
n = len(lines)
for i in range(n):
    line = lines[i].split()  # 将单词与参数分割，以数组形式存储
    trained_dict[line[0].decode('utf-8').upper()] = [float(line[j]) for j in range(1, 51)]
    # 每一句话的数组第一个为单词，与之对应的是参数数组

# 初始化
iter_times = 50
alpha = 0.001

# 程序开始
data = temp[1:]
batch_size = 500

# 随机初始化
random.seed(2025)
random_embedding = Random_embedding(data=data)
random_embedding.get_words()  # 找到所有单词并标记ID
random_embedding.get_id()  # 找到每个句子拥有的单词ID

# 预训练模型初始化
random.seed(2025)
glove_embedding = Glove_embedding(data=data, trained_dict=trained_dict)
glove_embedding.get_words()  # 找到所有单词并标记ID
glove_embedding.get_id()  # 找到每个句子拥有的单词ID

NN_embedding_plot(random_embedding, glove_embedding, alpha, batch_size, iter_times)
