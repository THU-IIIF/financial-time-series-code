# 第5章正文代码清单
L, h = 20, 1
N = T - L - h + 1              # 对应正文中的样本数量公式
X, Y = [], []
for t in range(L, T-h+1):
    X.append(y[t-L:t])          # 长度为L的历史窗口
    Y.append(y[t-1+h])          # 未来第h期的标签
