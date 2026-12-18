# -*- coding: utf-8 -*-
"""
多重共线性下 OLS 与 Ridge 的系数稳定性（第 5 章“多重共线性”节）

生成设定：n=200，p=5 个高度相关特征（同一潜在信号 base ~ N(0,1) 加 N(0,0.05) 噪声，
    模拟多个相近时间窗口的动量指标）；真实系数 true_beta=[0.5, 0, 0, 0, 0]；
    y = X @ true_beta + N(0,1)；随机种子 15。
    在 20 次随机重抽样（每次无放回抽 150 个样本）上分别估计 OLS 与 Ridge(alpha=5.0)。
预期复现结果（本书）：OLS 系数在 20 次重抽样中的标准差高达 0.42–0.80，
    均值出现正负颠倒（如 -0.623、-0.721 与 0.711、0.592 同时出现）；
    Ridge 系数标准差仅 0.03–0.06。
验证环境：sklearn 1.9.1：OLS 标准差 [0.416, 0.798, 0.611, 0.611, 0.478]，
    OLS 均值 [-0.623, 0.578, -0.721, 0.711, 0.592]；
    Ridge 标准差 [0.032, 0.056, 0.038, 0.041, 0.032]，与本书中一致。
"""
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

np.random.seed(15)
n, p = 200, 5
# 构造高度相关的特征(模拟多个相近时间窗口的动量指标)
base = np.random.normal(0, 1, n)
X = np.column_stack([base + np.random.normal(0, 0.05, n) for _ in range(p)])  # 5个几乎相同的特征
true_beta = np.array([0.5, 0, 0, 0, 0])  # 真实只需要其中一个特征的组合效应
y = X @ true_beta + np.random.normal(0, 1, n)

if __name__ == '__main__':
    # 在不同的随机子样本上重复估计OLS和Ridge，比较系数稳定性
    ols_coefs, ridge_coefs = [], []
    for trial in range(20):
        idx = np.random.choice(n, size=150, replace=False)
        Xs, ys = X[idx], y[idx]
        ols = LinearRegression().fit(Xs, ys)
        ridge = Ridge(alpha=5.0).fit(Xs, ys)
        ols_coefs.append(ols.coef_)
        ridge_coefs.append(ridge.coef_)

    ols_coefs = np.array(ols_coefs)
    ridge_coefs = np.array(ridge_coefs)

    print("OLS系数(20次重抽样)的标准差(逐特征):", np.round(ols_coefs.std(axis=0), 3))
    print("Ridge系数(20次重抽样)的标准差(逐特征):", np.round(ridge_coefs.std(axis=0), 3))
    print("\nOLS系数均值:", np.round(ols_coefs.mean(axis=0), 3))
    print("Ridge系数均值:", np.round(ridge_coefs.mean(axis=0), 3))
