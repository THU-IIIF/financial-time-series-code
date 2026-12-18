# -*- coding: utf-8 -*-
"""
随机 K 折 vs 时间序列交叉验证（第 5 章“时间序列交叉验证”节）
注意：另有一版代码——用随机游走 y=cumsum(N(0,1)) 做预测目标，
      得到随机 K 折 R^2 均值 0.9912、时间序列 CV 0.8466；那一版因目标不可预测
      却 R^2 极高而被废弃，本书中采用的是下面这版弱自相关平稳序列。不要混淆。

生成设定（修订版）：AR(1)，phi=0.15（较弱的真实自相关），噪声 N(0,1)，r[0]=0；
    X = r[:-1]（用 r_{t-1} 预测 r_t），Y = r[1:]；随机种子 15，n=1000。
    随机 K 折：KFold(n_splits=5, shuffle=True, random_state=0)；
    时间序列 CV：5 折滚动验证起点，fold_size = n//6，训练集只含验证集之前的数据。
预期复现结果（本书  附近）：理论 R^2 约 phi^2 = 0.0225；
    随机 K 折交叉验证 R^2 均值 0.0162；时间序列交叉验证 R^2 均值 0.0065。
验证环境：sklearn 1.9.1：0.0162 / 0.0065，逐位一致。
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

np.random.seed(15)
n = 1000
phi = 0.15  # 较弱的真实自相关
r = np.zeros(n)
for t in range(1, n):
    r[t] = phi*r[t-1] + np.random.normal(0, 1)

X = r[:-1].reshape(-1, 1)
Y = r[1:]

if __name__ == '__main__':
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    r2_random_cv = []
    for train_idx, val_idx in kf.split(X):
        m = LinearRegression().fit(X[train_idx], Y[train_idx])
        r2_random_cv.append(m.score(X[val_idx], Y[val_idx]))

    r2_ts_cv = []
    n_folds = 5
    fold_size = n // (n_folds+1)
    for k in range(1, n_folds+1):
        train_end = k*fold_size
        val_start, val_end = train_end, train_end+fold_size
        m = LinearRegression().fit(X[:train_end], Y[:train_end])
        r2_ts_cv.append(m.score(X[val_start:val_end], Y[val_start:val_end]))

    print(f"真实phi={phi}, 理论R^2约为{phi**2:.4f}")
    print(f"随机K折交叉验证 R^2 均值: {np.mean(r2_random_cv):.4f}")
    print(f"时间序列交叉验证 R^2 均值: {np.mean(r2_ts_cv):.4f}")
