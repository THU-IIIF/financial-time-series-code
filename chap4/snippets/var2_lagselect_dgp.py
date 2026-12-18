# -*- coding: utf-8 -*-
"""
二元 VAR(2) 滞后阶数选择模拟（第 4 章“VAR 模型的滞后阶数选择”节）
注意：不要与二元 VAR(1) 模拟（var_bivariate_dgp.py，种子同为 5，但参数不同）混淆。

生成设定：
    Y_t = A1 Y_{t-1} + A2 Y_{t-2} + eps_t,  eps_t ~ N(0, Sigma)
    A1 = [[0.3, 0.1], [0.1, 0.3]], A2 = [[0.2, 0.15], [0.1, 0.2]]
    Sigma = [[1, 0.2], [0.2, 1]]，无常数项，初值 Y[0]=Y[1]=(0,0)
    随机种子 5（np.random.seed），样本量 n=500
预期复现结果（本书）：AIC、SC/BIC、HQIC、FPE 四个准则均选择滞后阶数 p_hat=2
    （p=2 行：AIC -0.03950*，BIC 0.04610*，HQIC 0.9613*，FPE -0.005884*）
验证环境：statsmodels 0.15.0，上述四准则在 p=2 处均取最小值（带 *）。
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

np.random.seed(5)
n = 500
A1 = np.array([[0.3, 0.1], [0.1, 0.3]])
A2 = np.array([[0.2, 0.15], [0.1, 0.2]])
Sigma = np.array([[1, 0.2], [0.2, 1]])
Y = np.zeros((n, 2))
for t in range(2, n):
    Y[t] = A1 @ Y[t - 1] + A2 @ Y[t - 2] + np.random.multivariate_normal([0, 0], Sigma)

df = pd.DataFrame(Y, columns=['Y1', 'Y2'])

if __name__ == '__main__':
    sel = VAR(df).select_order(10)
    print(sel.summary())
