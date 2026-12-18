# -*- coding: utf-8 -*-
"""
数据泄漏演示：全样本标准化 vs 训练期标准化（第 4 章“模型设定中的数据泄漏问题”节）

生成设定：
    x = cumsum(N(0.02, 1))，即带漂移 0.02 的随机游走
    训练/测试划分：前 70% 为训练期，后 30% 为测试期
    随机种子 5（np.random.seed），样本量 n=500
预期复现结果（本书）：全样本均值 12.705，训练期均值 9.905；
    错误做法（用全样本均值/标准差标准化）后测试集均值 1.100；
    正确做法（只用训练期均值/标准差）后测试集均值 2.081。
验证结果：12.705 / 9.905 / 1.100 / 2.081，四数逐位一致。
"""
import numpy as np

np.random.seed(5)
n = 500
x = np.cumsum(np.random.normal(0.02, 1, n))  # 带轻微趋势的序列

split = int(n*0.7)
train, test = x[:split], x[split:]

if __name__ == '__main__':
    # 错误做法：用全样本（含测试期）计算均值和标准差
    mean_all, std_all = x.mean(), x.std()
    test_std_wrong = (test - mean_all) / std_all

    # 正确做法：只用训练期数据计算均值和标准差，应用到测试期
    mean_train, std_train = train.mean(), train.std()
    test_std_correct = (test - mean_train) / std_train

    print(f"全样本均值: {mean_all:.3f}, 训练期均值: {mean_train:.3f}")
    print(f"错误标准化后测试集均值: {test_std_wrong.mean():.3f}")
    print(f"正确标准化后测试集均值: {test_std_correct.mean():.3f}")
