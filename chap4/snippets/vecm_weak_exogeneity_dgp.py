# -*- coding: utf-8 -*-
"""
二元 VECM 弱外生性模拟（第 4 章“协整关系与误差修正机制”节）
      deterministic='co' 与本书中一致）。
注意：X[t] 的递推式末尾含一项“- np.random.normal(0, 0.3)*0”，即恒为 0，
      保留——它仍消耗一次随机数抽取，删掉会改变后续随机流、复现结果会变。

生成设定：构造一个真实的协整系统：Y 调整，X 几乎不调整（X 具有弱外生性）
    common_trend = cumsum(N(0,1))；X = common_trend + N(0, 0.3)
    Y[0] = beta1 * X[0]；t>=1：ect = Y[t-1] - beta1*X[t-1]
        Y[t] = Y[t-1] + alpha_Y*ect + N(0, 0.4)
        X[t] = X[t-1] + alpha_X*ect + N(0, 0.3) + Δcommon_trend - N(0,0.3)*0
    beta1 = 1.2，alpha_Y = -0.15，alpha_X = -0.01
    随机种子 3（np.random.seed），样本量 n=800
预期复现结果（本书  附近）：alpha_hat_Y = -0.144（t=-19.49，高度显著），
    alpha_hat_X = -0.010（t=-0.48，不显著）；协整向量 beta = (1, -1.185)。
验证环境：statsmodels 0.15.0：alpha=[-0.1444, -0.0095]，
    t=[-19.49, -0.48]，beta=[1, -1.185]，与本书中数字一致。
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM

np.random.seed(3)
n = 800
# 构造一个真实的协整系统：Y调整，X几乎不调整（X具有弱外生性）
beta1_true = 1.2
alpha_Y_true = -0.15
alpha_X_true = -0.01  # 接近0，弱外生

common_trend = np.cumsum(np.random.normal(0, 1, n))
X = common_trend + np.random.normal(0, 0.3, n)
Y = np.zeros(n)
Y[0] = beta1_true * X[0]
for t in range(1, n):
    ect_prev = Y[t-1] - beta1_true * X[t-1]
    Y[t] = Y[t-1] + alpha_Y_true*ect_prev + np.random.normal(0, 0.4)
    X[t] = X[t-1] + alpha_X_true*ect_prev + np.random.normal(0, 0.3) + (common_trend[t]-common_trend[t-1]) - np.random.normal(0,0.3)*0

df = pd.DataFrame({'Y': Y, 'X': X})

if __name__ == '__main__':
    vecm = VECM(df, k_ar_diff=1, coint_rank=1, deterministic='co')
    res = vecm.fit()
    print("调整系数 alpha (对应Y和X方程):")
    print(res.alpha)
    print("\n协整向量 beta:")
    print(res.beta)
    print("\nalpha的标准误:")
    print(res.stderr_alpha)
    print("\nalpha的t值:")
    print(res.tvalues_alpha)
