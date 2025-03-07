import numpy
import csv
import random
from feature import Bag, Gram
from comparison_plot import alpha_gradient_plot

# 数据读取
with open('train.tsv') as f:
    trainReader = csv.reader(f, delimiter='\t')
    train = list(trainReader)

with open('test.tsv') as f:
    testReader = csv.reader(f, delimiter='\t')
    test = list(testReader)

with open('sampleSubmission.csv') as f:
    sampleReader = csv.DictReader(f)
    sample = {}
    for line in sampleReader:
        sample[line['PhraseId']] = line['Sentiment']

for term in test[1:]:
    term.append(sample[term[0]])

# 初始化
data = [train[1:] + test[1:], train[1:], test[1:]]
max_item = 1000  # 样本最大数量
random.seed(2025)
numpy.random.seed(2025)

# 特征提取
# 词袋模型
bag = Bag(data, max_item)
bag.get_words()
bag.get_matrix()

# N-gram模型
gram = Gram(data, dimension=2, max_item=max_item)
gram.get_words()
gram.get_matrix()

# 画图
alpha_gradient_plot(bag, gram, 10000, 10)  # 计算10000次
# alpha_gradient_plot(bag, gram, 100000, 10)  # 计算100000次
