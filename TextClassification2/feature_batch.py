# 特征提取feature_batch
import random
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch


def data_split(data, test_rate=0.3):
    train = list()
    test = list()
    for sentence in data:
        if random.random() > test_rate:
            train.append(sentence)
        else:
            test.append(sentence)

    return train, test


class Random_embedding():
    # 随机初始化
    def __init__(self, data, test_rate=0.3):
        self.dict_words = dict()  # 单词到ID的映射
        data.sort(key=lambda x: len(x[2].split()))  # 按照句子长度排序，短的在前
        self.data = data
        self.len_words = 0
        self.train, self.test = data_split(data, test_rate=test_rate)
        self.train_y = [int(term[3]) for term in self.train]
        self.test_y = [int(term[3]) for term in self.test]
        self.train_matrix = list()  # 训练集的单词ID列表，叠成一个矩阵
        self.test_matrix = list()  # 测试集的单词ID列表，叠成一个矩阵

    def get_words(self):
        for term in self.data:
            s = term[2]  # 取句子
            s = s.upper()  # 转为大写
            words = s.split()  # 分成单词
            for word in words:
                if word not in self.dict_words:
                    self.dict_words[word] = len(self.dict_words) + 1  # padding是第0个，所以加一，第一个为0
        self.len_words = len(self.dict_words)  # 单词数目

    def get_id(self):
        # 训练集
        for term in self.train:
            s = term[2]
            s = s.upper()
            words = s.split()
            item = [self.dict_words[word] for word in words]  # 找到id列表（未进行padding）
            self.train_matrix.append(item)
        # 测试集
        for term in self.test:
            s = term[2]
            s = s.upper()
            words = s.split()
            item = [self.dict_words[word] for word in words]
            self.test_matrix.append(item)
        self.len_words += 1  # 单词数目（包括padding的ID：0）


class Glove_embedding():
    def __init__(self, data, trained_dict, test_rate=0.3):
        self.dict_words = dict()  # 单词到ID的映射
        self.trained_dict = trained_dict  # 记录预训练词向量模型
        data.sort(key=lambda x: len(x[2].split()))
        self.data = data
        self.len_words = 0  # 单词数目（包括padding的ID：0）
        self.train, self.test = data_split(data, test_rate=test_rate)
        self.train_y = [int(term[3]) for term in self.train]
        self.test_y = [int(term[3]) for term in self.test]
        self.train_matrix = list()  # 训练集的单词ID列表，叠成一个矩阵
        self.test_matrix = list()  # 测试集的单词ID列表，叠成一个矩阵
        self.embedding = list()  # 抽取出用到的（预训练模型的）单词

    def get_words(self):
        self.embedding.append([0] * 50)  # 先填充词向量
        for term in self.data:
            s = term[2]  # 取句子
            s = s.upper()  # 转大写
            words = s.split()
            for word in words:
                if word not in self.dict_words:
                    self.dict_words[word] = len(self.dict_words) + 1  # padding是第0个
                    if word in self.trained_dict:  # 如果预训练模型有这个单词，直接记录词向量
                        self.embedding.append(self.trained_dict[word])
                    else:  # 预训练模型中没有这个单词，初始化该单词对应的词向量为0向量
                        self.embedding.append([0] * 50)
        self.len_words = len(self.dict_words)  # 单词数目（未包括padding的ID：0）

    def get_id(self):
        # train
        for term in self.train:
            s = term[2]
            s = s.upper()
            words = s.split()
            item = [self.dict_words[word] for word in words]  # 找到id列表
            self.train_matrix.append(item)
        for term in self.test:
            s = term[2]
            s = s.upper()
            words = s.split()
            item = [self.dict_words[word] for word in words]
            self.test_matrix.append(item)
        self.len_words += 1  # 单词数目（未包括padding的ID：0）


class ClsDataset(Dataset):
    # 自定义数据集的结构
    def __init__(self, sentence, emotion):
        self.sentence = sentence  # 句子
        self.emotion = emotion  # 情感

    def __getitem__(self, item):
        return self.sentence[item], self.emotion[item]

    def __len__(self):
        return len(self.emotion)


def collate_fn(batch_data):
    # 自定义数据集的内数据返回方式，并进行padding
    sentence, emotion = zip(*batch_data) # 打包分组
    sentences = [torch.LongTensor(sent) for sent in sentence]  # 把句子变成Longtensor类型
    padded_sents = pad_sequence(sentences, batch_first=True, padding_value=0)  # 自动padding操作
    return torch.LongTensor(padded_sents), torch.LongTensor(emotion)


def get_batch(x, y, batch_size):
    # 利用dataloader划分batch
    dataset = ClsDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True, collate_fn=collate_fn)
    # drop_last指不利用最后一个不完整的batch
    return dataloader
