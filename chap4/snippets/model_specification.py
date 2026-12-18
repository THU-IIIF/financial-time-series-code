# 第4章正文代码清单
split = int(n * 0.7)
train, test = x[:split], x[split:]

# 错误做法：用全样本（含测试期）计算均值和标准差
mean_all, std_all = x.mean(), x.std()
test_std_wrong = (test - mean_all) / std_all

# 正确做法：只用训练期数据估计变换参数，再应用到测试期
mean_train, std_train = train.mean(), train.std()
test_std_correct = (test - mean_train) / std_train
