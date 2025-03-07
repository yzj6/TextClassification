import numpy
import random


def data_split(data, rate=0.3, max_item=1000):
    """把数据按一定比例划分成训练集和测试集"""
    train = list()
    test = list()

    # 只采用训练集数据内进行分割成新训练集和新测试集
    # i = 0
    # for datum in data[1]:
    #     i += 1
    #     if random.random() > rate:
    #         train.append(datum)
    #     else:
    #         test.append(datum)
    #     if i > max_item:
    #         break

    i = 0
    for datum in data[1]:
        i += 1
        if random.random() > rate:
            train.append(datum)
        if i > max_item:
            break

    i = 0
    for datum in data[2]:
        i += 1
        if random.random() > rate:
            test.append(datum)
        if i > max_item:
            break

    return train, test


class Bag:
    """Bag of words"""

    def __init__(self, my_data, max_item=1000):
        self.max_item = max_item
        self.dict_words = dict()  # 词库 单词到单词编号的映射
        self.len = 0  # 记录所有句子有几种单词 即词库大小
        self.train, self.test = data_split(my_data, rate=0.3, max_item=max_item)
        self.data = self.train + self.test
        self.train_y = [int(term[3]) for term in self.train]  # 训练集类别
        self.test_y = [int(term[3]) for term in self.test]  # 测试集类别
        # 这里X里的每个x用行向量 便于取出单个x
        self.train_matrix = None  # 训练集的0-1矩阵（每行一个句子） 表现每句话出现了哪些单词
        self.test_matrix = None  # 测试集的0-1矩阵（每行一个句子） 表现每句话出现了哪些单词

    def get_words(self):  # 建立dict_words
        for term in self.data:
            s = term[2]  # 取第三列的句子
            s = s.upper()  # 记得要全部转化为大写！！（或者全部小写，否则一个单词例如i，I会识别成不同的两个单词）
            words = s.split()  # 句子拆分为单词
            for word in words:  # 一个一个单词寻找
                if word not in self.dict_words:
                    self.dict_words[word] = len(self.dict_words)  # 用递增的映射表总长度为单词进行编号
        self.len = len(self.dict_words)
        self.test_matrix = numpy.zeros((len(self.test), self.len+1))  # 初始化0-1矩阵 行向量组 +1代表偏移量b
        self.train_matrix = numpy.zeros((len(self.train), self.len+1))  # 初始化0-1矩阵 行向量组 +1代表偏移量b

    def get_matrix(self):  # 建立train_matrix和test_matrix
        for i in range(len(self.train)):  # 训练集矩阵
            s = self.train[i][2]
            words = s.split()
            for word in words:
                word = word.upper()
                self.train_matrix[i][self.dict_words[word]] = 1  # 第i句每个单词的对应编号j 将矩阵i行j列标1
            self.train_matrix[i][self.len] = 1  # 偏移量b
        for i in range(len(self.test)):  # 测试集矩阵
            s = self.test[i][2]
            words = s.split()
            for word in words:
                word = word.upper()
                self.test_matrix[i][self.dict_words[word]] = 1  # 第i句每个单词的对应编号j 将矩阵i行j列标1
            self.test_matrix[i][self.len] = 1  # 偏移量b


class Gram:
    """N-gram"""

    def __init__(self, my_data, dimension=2, max_item=1000):
        self.max_item = max_item
        self.dict_words = dict()  # 特征到t正编号的映射
        self.len = 0  # 记录有多少个特征
        self.dimension = dimension  # 决定使用几元特征 即N-gram的N
        self.train, self.test = data_split(my_data, rate=0.3, max_item=max_item)
        self.data = self.train + self.test
        self.train_y = [int(term[3]) for term in self.train]  # 训练集类别
        self.test_y = [int(term[3]) for term in self.test]  # 测试集类别
        # 这里X里的每个x用行向量 便于取出单个x
        self.train_matrix = None  # 训练集的0-1矩阵（每行一个句子） 表现每句话出现了哪些单词
        self.test_matrix = None  # 测试集的0-1矩阵（每行一个句子） 表现每句话出现了哪些单词

    def get_words(self):
        for d in range(1, self.dimension + 1):  # 提取 1-gram, 2-gram,..., N-gram 特征 [1,dimension+1)
            for term in self.data:
                s = term[2]
                s = s.upper()  # 记得要全部转化为大写！！（或者全部小写，否则一个单词例如i，I会识别成不同的两个单词）
                words = s.split()
                for i in range(len(words) - d + 1):  # 一个一个特征找 d个词为一组词组 1~d,...,i~i+d-1,...,n-d+1~n
                    temp = words[i:i + d]  # [i,i+d)
                    temp = "_".join(temp)  # 形成i d-gram 特征 d个词之间用‘_’连接
                    if temp not in self.dict_words:
                        self.dict_words[temp] = len(self.dict_words)  # 给词组进行编号
        self.len = len(self.dict_words)
        self.test_matrix = numpy.zeros((len(self.test), self.len+1))  # 训练集矩阵初始化 +1代表偏移量b
        self.train_matrix = numpy.zeros((len(self.train), self.len+1))  # 测试集矩阵初始化 +1代表偏移量b

    def get_matrix(self):
        for d in range(1, self.dimension + 1):
            for i in range(len(self.train)):  # 训练集矩阵
                s = self.train[i][2]
                s = s.upper()
                words = s.split()
                for j in range(len(words) - d + 1):
                    temp = words[j:j + d]
                    temp = "_".join(temp)
                    self.train_matrix[i][self.dict_words[temp]] = 1
                self.train_matrix[i][self.len] = 1  # 偏移量b
            for i in range(len(self.test)):  # 测试集矩阵
                s = self.test[i][2]
                s = s.upper()
                words = s.split()
                for j in range(len(words) - d + 1):
                    temp = words[j:j + d]
                    temp = "_".join(temp)
                    self.test_matrix[i][self.dict_words[temp]] = 1
                self.test_matrix[i][self.len] = 1  # 偏移量b
