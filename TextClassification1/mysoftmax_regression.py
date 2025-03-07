import numpy
import random


class Softmax:
    """Softmax regression"""

    def __init__(self, sample_len, typenum, feature):
        self.sample_len = sample_len  # 训练集样本个数
        self.typenum = typenum  # （情感）类型数量 0~4
        self.feature = feature  # 0-1向量的长度 即词库大小
        self.W = numpy.random.randn(feature+1, typenum)  # 参数矩阵W初始化[词库大小][类型数量]
        # +1多出来的一行代表偏移量b的值 y=WX+b => y=(W,b)*(X)
        #                                            (1)

    def softmax_calculation(self, x):
        """x是向量，计算softmax值"""
        exp = numpy.exp(x - numpy.max(x))  # 先减去最大值防止指数太大溢出
        return exp / exp.sum()  # softmax函数公式 将分数转化为概率

    def softmax_all(self, wtx):
        """wtx是矩阵，即许多向量叠在一起，按行计算softmax值"""
        wtx -= numpy.max(wtx, axis=1, keepdims=True)  # 先减去行最大值防止指数太大溢出
        wtx = numpy.exp(wtx)
        wtx /= numpy.sum(wtx, axis=1, keepdims=True)
        return wtx

    def change_y(self, y):
        """把（情感）种类转换为一个one-hot向量"""
        ans = numpy.array([0] * self.typenum)
        ans[y] = 1  # 对应情绪类型置1 即100%是该情绪
        return ans.reshape(-1, 1)

    def prediction(self, X):
        """给定0-1矩阵X，计算每个句子的y_hat值（概率）"""
        prob = self.softmax_all(X.dot(self.W))  # y=W.T·x => y.T=x.T·W
        return prob.argmax(axis=1)  # 每行最大值对应的标签 即情绪种类

    def correct_rate(self, train, train_y, test, test_y):
        """计算训练集和测试集的准确率"""
        # train set
        n_train = len(train)
        pred_train = self.prediction(train)  # 模型算出的y
        train_correct = sum([train_y[i] == pred_train[i] for i in range(n_train)]) / n_train  # 计算模型结果和实际结果相符的正确率
        # test set
        n_test = len(test)
        pred_test = self.prediction(test)
        test_correct = sum([test_y[i] == pred_test[i] for i in range(n_test)]) / n_test
        print(train_correct, test_correct)
        return train_correct, test_correct

    def regression(self, X, y, alpha, times, strategy="mini", mini_size=100):
        """Softmax regression"""
        if self.sample_len != len(X) or self.sample_len != len(y):
            raise Exception("Sample size does not match!")  # 样本个数不匹配


        if strategy == "mini":  # mini-batch 每次样本随机抽部分
            for i in range(times):
                increment = numpy.zeros((self.feature+1, self.typenum))  # 总梯度 初始为0 矩阵[词库大小][类型数量]
                for j in range(mini_size):  # 每次随机抽mini_size次
                    k = random.randint(0, self.sample_len - 1)  # 样本X中随机抽1个句子X[k]
                    # reshape(-1,1)把一维数组重塑成列向量  W.T[类型数量][词库大小]·x[词库大小][1]=wTx[类型数量][1] 得到每个类型情绪的分数
                    yhat = self.softmax_calculation(self.W.T.dot(X[k].reshape(-1, 1)))  # 得到估计值矩阵[类型数量][1]
                    # 交叉熵损失函数求偏导 W.T-=(实际对应每种情绪的概率y-估计对应每种情绪的概率y_hat)·X.T => W-=X·(y-y_hat).T
                    increment += X[k].reshape(-1, 1).dot((self.change_y(y[k]) - yhat).T)  # 梯度加和
                # print(i * mini_size)
                self.W += alpha / mini_size * increment  # 学习率*样本梯度平均值 更新参数w
        elif strategy == "shuffle":  # 随机梯度 每次样本随机抽一个
            for i in range(times):
                k = random.randint(0, self.sample_len - 1)  # 每次只抽一个
                yhat = self.softmax_calculation(self.W.T.dot(X[k].reshape(-1, 1)))
                increment = X[k].reshape(-1, 1).dot((self.change_y(y[k]) - yhat).T)  # 计算梯度
                self.W += alpha * increment  # 参数更新
                # if not (i % 10000):
                #     print(i)
        elif strategy == "batch":  # 整批量梯度 每次样本全遍历
            for i in range(times):
                increment = numpy.zeros((self.feature+1, self.typenum))  # 梯度初始为0矩阵
                for j in range(self.sample_len):  # 所有样本都要计算
                    yhat = self.softmax_calculation(self.W.T.dot(X[j].reshape(-1, 1)))
                    increment += X[j].reshape(-1, 1).dot((self.change_y(y[j]) - yhat).T)  # 梯度加和
                # print(i)
                self.W += alpha / self.sample_len * increment  # 参数更新
        else:
            raise Exception("Unknown strategy")
