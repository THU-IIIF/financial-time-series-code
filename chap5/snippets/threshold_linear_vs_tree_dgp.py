# -*- coding: utf-8 -*-
"""
阈值效应：线性模型 vs 决策树（第 5 章“金融时间序列中的非线性”节）
注意：同一阈值机制还用于单棵树 vs 随机森林预测方差例子（种子 23）
      与五类模型统一比较例子（种子 23）中复用；本文件是
      线性 vs 决策树版本（种子 17，n=2000，训练 1500）。

生成设定：市场状态变量 z ~ U(0,2)（如波动率水平），x ~ N(0,1)；
    真实机制：低波动时 x 几乎不影响 y；高波动时 x 有强烈正向影响（阈值效应）
    阈值 c=1.0，beta_low=0.05，beta_high=0.8；
    y = 0.05*x（z<=1）或 0.8*x（z>1）+ N(0, 0.5)；
    随机种子 17，n=2000，训练期 train_n=1500。
    线性模型：只用 x 和 z 作为加性特征；决策树：max_depth=3，random_state=0。
预期复现结果（本书）：线性模型样本外 RMSE 0.625，决策树降至 0.548
    （改善约 12.4%）；线性模型对 x 的系数为单一固定值 0.457，
    落在真实低状态系数（0.05）与高状态系数（0.8）之间。
验证环境：sklearn 1.9.1：线性 RMSE 0.6254，决策树 RMSE 0.5477，
    线性模型 x 系数 0.457，与本书中一致。
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

np.random.seed(17)
n = 2000

# 市场状态变量(如波动率水平)
z = np.random.uniform(0, 2, n)
x = np.random.normal(0, 1, n)

# 真实机制：低波动时x几乎不影响y；高波动时x有强烈正向影响（阈值效应）
c = 1.0
beta_low, beta_high = 0.05, 0.8
y = np.where(z <= c, beta_low*x, beta_high*x) + np.random.normal(0, 0.5, n)

train_n = 1500
X_train = np.column_stack([x[:train_n], z[:train_n]])
X_test = np.column_stack([x[train_n:], z[train_n:]])
y_train, y_test = y[:train_n], y[train_n:]

if __name__ == '__main__':
    # 线性模型：只用x和z作为加性特征，无法表达阈值交互
    lin = LinearRegression().fit(X_train, y_train)
    pred_lin = lin.predict(X_test)
    rmse_lin = np.sqrt(mean_squared_error(y_test, pred_lin))

    # 决策树：可以自动学习阈值效应
    tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_train, y_train)
    pred_tree = tree.predict(X_test)
    rmse_tree = np.sqrt(mean_squared_error(y_test, pred_tree))

    print(f"线性模型样本外RMSE: {rmse_lin:.4f}")
    print(f"决策树模型样本外RMSE: {rmse_tree:.4f}")
    print(f"改善幅度: {(rmse_lin-rmse_tree)/rmse_lin*100:.1f}%")
    print(f"\n线性模型中x的系数(单一固定值): {lin.coef_[0]:.3f}")
    print(f"真实低波动系数: {beta_low}, 真实高波动系数: {beta_high}")
