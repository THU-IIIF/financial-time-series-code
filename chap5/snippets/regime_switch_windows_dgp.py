# -*- coding: utf-8 -*-
"""
机制转变下扩展窗口 vs 滚动窗口（第 5 章“窗口选择与机制转变”节）

生成设定：AR(1)，前半段 phi=0.5，第 600 期之后机制变为 phi=-0.3，
    噪声 N(0,1)，y[0]=0；随机种子 19，n=1000。
    评价区间：切换点之后 200 期（t=600..799）；滚动窗口长度 W_roll=100；
    扩展窗口用从头到 t-1 的全部数据，滚动窗口只用最近 100 期。
预期复现结果（本书）：扩展窗口 RMSE 1.200，滚动窗口 RMSE 1.039。
验证环境：sklearn 1.9.1：扩展 1.2004，滚动 1.0391，与本书中一致。
"""
import numpy as np
from sklearn.linear_model import LinearRegression

np.random.seed(19)
n = 1000
# 构造一个存在真实机制转变(regime shift)的序列：
# 前半段 phi=0.5，后半段(第600期之后)机制改变为phi=-0.3（例如市场结构发生变化）
phi1, phi2, switch = 0.5, -0.3, 600
y = np.zeros(n)
for t in range(1, n):
    phi = phi1 if t < switch else phi2
    y[t] = phi*y[t-1] + np.random.normal(0, 1)

X_all = y[:-1].reshape(-1, 1)
Y_all = y[1:]

# 在切换点之后的一段区间做滚动评价，比较扩展窗口与滚动窗口
eval_start, eval_end = switch, switch+200
W_roll = 100  # 滚动窗口长度

if __name__ == '__main__':
    err_expand, err_roll = [], []
    for t in range(eval_start, eval_end):
        # 扩展窗口：用从头到t-1的全部数据
        Xe, Ye = X_all[:t-1], Y_all[:t-1]
        me = LinearRegression().fit(Xe, Ye)
        pred_e = me.predict(X_all[t-1:t])[0]
        err_expand.append((Y_all[t-1] - pred_e)**2)

        # 滚动窗口：只用最近W_roll期
        Xr, Yr = X_all[t-1-W_roll:t-1], Y_all[t-1-W_roll:t-1]
        mr = LinearRegression().fit(Xr, Yr)
        pred_r = mr.predict(X_all[t-1:t])[0]
        err_roll.append((Y_all[t-1] - pred_r)**2)

    rmse_expand = np.sqrt(np.mean(err_expand))
    rmse_roll = np.sqrt(np.mean(err_roll))
    print("机制切换后200期样本外表现：")
    print(f"扩展窗口 RMSE: {rmse_expand:.4f}")
    print(f"滚动窗口(W=100) RMSE: {rmse_roll:.4f}")
    print(f"滚动窗口相对改善: {(rmse_expand-rmse_roll)/rmse_expand*100:.1f}%")
