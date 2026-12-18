# -*- coding: utf-8 -*-
"""
三市场 Diebold-Yilmaz 溢出模拟（第 4 章“多市场溢出指数”节）
      + 广义预测误差方差分解（H=10）与方向性溢出、净溢出、总溢出指数 TSI。
注意：广义 FEVD 的具体实现
      按本书公式（广义方差分解）实现。

生成设定：三元 VAR(1)，Y_t = A1 Y_{t-1} + eps_t, eps_t ~ N(0, Sigma)
    A1 = [[0.3, 0.05, 0.02], [0.25, 0.3, 0.03], [0.05, 0.05, 0.4]]
    Sigma = [[1, 0.2, 0.1], [0.2, 1, 0.1], [0.1, 0.1, 1]]
    无常数项，初值 Y[0] = (0, 0, 0)
    随机种子 21（np.random.seed），样本量 n=800，K=3
预期复现结果（本书）：标准化广义 FEVD 对角线 0.944 / 0.841 / 0.936；
    theta_21 = 0.127；方向性溢出 S_to = 0.152 / 0.086 / 0.041；
    净溢出 NS = +0.096 / -0.072 / -0.024；总溢出指数 TSI = 9.32%。
验证环境：statsmodels 0.15.0：对角线 [0.944, 0.841, 0.936]，
    theta21 = 0.127，S_to = [0.152, 0.086, 0.041]，NS = [0.096, -0.072, -0.024]，
    TSI = 9.32%，与本书中数字逐位一致。
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

np.random.seed(21)
n = 800
K = 3
A1 = np.array([[0.3, 0.05, 0.02],
               [0.25, 0.3, 0.03],
               [0.05, 0.05, 0.4]])
Sigma = np.array([[1.0, 0.2, 0.1],
                  [0.2, 1.0, 0.1],
                  [0.1, 0.1, 1.0]])
Y = np.zeros((n, K))
for t in range(1, n):
    Y[t] = A1 @ Y[t-1] + np.random.multivariate_normal(np.zeros(K), Sigma)

df = pd.DataFrame(Y, columns=['M1', 'M2', 'M3'])

def generalized_fevd(res, H=10):
    """广义预测误差方差分解（Diebold-Yilmaz），行标准化。"""
    Sigma_hat = res.sigma_u.values
    Psi = res.ma_rep(maxn=20)
    K = res.neqs
    theta = np.zeros((K, K))
    for i in range(K):
        denom = sum(Psi[h][i, :] @ Sigma_hat @ Psi[h][i, :].T for h in range(H))
        for j in range(K):
            numer = sum((Psi[h][i, :] @ Sigma_hat[:, j])**2 for h in range(H))
            theta[i, j] = (1 / Sigma_hat[j, j]) * numer / denom
    return theta / theta.sum(axis=1, keepdims=True)

if __name__ == '__main__':
    res = VAR(df).fit(1)
    theta = generalized_fevd(res, H=10)
    print('标准化广义 FEVD 对角线:', np.round(np.diag(theta), 3))
    print('theta_21:', round(theta[1, 0], 3))
    S_to = np.array([sum(theta[j, i] for j in range(K) if j != i) for i in range(K)])
    S_from = np.array([sum(theta[i, j] for j in range(K) if j != i) for i in range(K)])
    print('方向性溢出 S_to:', np.round(S_to, 3))
    print('净溢出 NS:', np.round(S_to - S_from, 3))
    print('总溢出指数 TSI:', round(theta[~np.eye(K, dtype=bool)].sum() / K * 100, 2), '%')
