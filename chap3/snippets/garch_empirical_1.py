# 第3章正文代码清单
import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000
# 用GJR-GARCH机制模拟一条具有杠杆效应和波动持续性的收益率序列
omega, alpha, gamma, beta = 0.03, 0.03, 0.08, 0.90
sigma2, eps = np.zeros(n), np.zeros(n)
sigma2[0] = omega / (1 - alpha - gamma/2 - beta)
for t in range(1, n):
    ind = 1.0 if eps[t-1] < 0 else 0.0
    sigma2[t] = omega + alpha*eps[t-1]**2 + gamma*eps[t-1]**2*ind + beta*sigma2[t-1]
    z = np.random.standard_t(6) / np.sqrt(6/4)  # 标准化t(6)新息
    eps[t] = np.sqrt(sigma2[t]) * z
r = 0.03 + eps  # 叠加真实日均收益mu=0.03
