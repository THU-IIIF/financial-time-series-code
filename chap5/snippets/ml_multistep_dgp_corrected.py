# -*- coding: utf-8 -*-
"""第 5 章递归 vs 直接多步预测：修正版实验代码

修正说明
--------
原始版本（同目录 ml_multistep_dgp.py）的直接法训练目标写成
Yh = y[h+1:n][:train_n]，使 h 步直接模型实际拟合的是 y[t] -> y[t+h+1]
（错位一步），评估时却按 h 步使用；本书原先引用的 h=1 数值
1.000 / 1.026 即由此产生。本文件仅改这一行：Yh = y[h:n][:train_n]。
其余与原始版本相同（含 sklearn 缺失时用 numpy 最小二乘实现的垫片）。

设定：y[t] = 0.5*y[t-1] + 0.3*tanh(y[t-1]) + N(0,1)，种子 11，n=800，
前 600 期训练，后 150 个起点滚动评估，H=8。

预期输出
--------
h       递归RMSE        直接RMSE
1       1.0003          1.0003
2       1.1407          1.1407
3       1.1898          1.1903
4       1.1938          1.2010
5       1.2205          1.2274
6       1.2425          1.2475
7       1.2515          1.2502
8       1.2557          1.2529

运行：python3 ml_multistep_dgp_corrected.py
"""

import numpy as np

try:
    from sklearn.linear_model import LinearRegression
except ImportError:
    # [本地兼容垫片，非原始代码] sklearn 未安装时，用 numpy 最小二乘实现
    # 与 sklearn.linear_model.LinearRegression 等价的单变量带截距 OLS：
    # 均为 min ||X beta + b - Y||^2 的最小二乘解（sklearn 内部同样用 lstsq/svd）。
    # 接口仅保留本实验用到的 fit / predict / coef_ / intercept_。
    class LinearRegression:  # noqa: N801  (与 sklearn 同名，便于直接复用下文)
        def fit(self, X, Y):
            X = np.asarray(X, dtype=float)
            Y = np.asarray(Y, dtype=float)
            A = np.column_stack([X, np.ones(len(X))])
            sol, *_ = np.linalg.lstsq(A, Y, rcond=None)
            self.coef_ = sol[:-1]
            self.intercept_ = sol[-1]
            return self

        def predict(self, X):
            X = np.asarray(X, dtype=float)
            return X @ self.coef_ + self.intercept_


# ================= 以下为修正版代码（原始代码仅改 Yh 一行） =================
np.random.seed(11)
n = 800
# 非线性自回归过程：真实动态包含非线性项，但预测模型仍用线性回归（模型误设定）
y = np.zeros(n)
for t in range(1, n):
    y[t] = 0.5*y[t-1] + 0.3*np.tanh(y[t-1]) + np.random.normal(0, 1)

train_n = 600
H = 8

# 递归：一步线性模型
X1 = y[:n-1].reshape(-1,1)[:train_n]
Y1 = y[1:n][:train_n]
model_1step = LinearRegression().fit(X1, Y1)

# 直接：每个h单独训练线性模型
direct_models = {}
for h in range(1, H+1):
    Xh = y[:n-h-1].reshape(-1,1)[:train_n]
    Yh = y[h:n][:train_n]
    direct_models[h] = LinearRegression().fit(Xh, Yh)

t0 = train_n
n_eval = 150
recur_errors = [[] for _ in range(H)]
direct_errors = [[] for _ in range(H)]

for start in range(t0, min(t0+n_eval, n-H-1)):
    x_pred = y[start]
    for h in range(1, H+1):
        y_hat = model_1step.predict([[x_pred]])[0]
        recur_errors[h-1].append((y[start+h] - y_hat)**2)
        x_pred = y_hat
    for h in range(1, H+1):
        y_hat_d = direct_models[h].predict([[y[start]]])[0]
        direct_errors[h-1].append((y[start+h] - y_hat_d)**2)

print("h\t递归RMSE\t直接RMSE")
for h in range(H):
    r_rmse = np.sqrt(np.mean(recur_errors[h]))
    d_rmse = np.sqrt(np.mean(direct_errors[h]))
    print(f"{h+1}\t{r_rmse:.4f}\t{d_rmse:.4f}")
