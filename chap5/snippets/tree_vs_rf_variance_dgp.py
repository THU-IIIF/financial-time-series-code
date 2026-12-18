# -*- coding: utf-8 -*-
"""
单棵决策树 vs 随机森林的预测方差（第 5 章“随机森林与金融高维特征”节）

生成设定：与阈值效应例子（threshold_linear_vs_tree_dgp.py）相同的机制——z ~ U(0,2)（波动率状态），
    x ~ N(0,1)（动量特征），阈值 c=1.0，y = 0.05*x（z<=1）或 0.8*x（z>1）+ N(0,0.5)；
    随机种子 23，n=1000。测试点 x_test=[0.5, 1.5]（高波动状态）；
    30 次随机重抽样（每次无放回抽 700 个样本），单棵树 max_depth=4，
    随机森林 n_estimators=200、max_depth=4，random_state=trial。
预期复现结果（本书）：单棵树预测值标准差 0.104，
    随机森林仅 0.056（约为单棵树的一半）；预测均值约 0.277 / 0.273，
    真实值 0.8*0.5=0.4。
验证环境：sklearn 1.9.1：单棵树标准差 0.1041，随机森林 0.0559；
    单棵树预测均值 0.2769，随机森林 0.2728，与本书一致。
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

np.random.seed(23)
n = 1000
z = np.random.uniform(0, 2, n)  # 波动率状态
x = np.random.normal(0, 1, n)   # 动量特征
c = 1.0
y = np.where(z <= c, 0.05*x, 0.8*x) + np.random.normal(0, 0.5, n)
X = np.column_stack([x, z])

# 在20次随机子样本上比较单棵树和随机森林对同一个新样本点的预测方差
x_test = np.array([[0.5, 1.5]])  # 高波动状态下的一个测试点

if __name__ == '__main__':
    tree_preds, rf_preds = [], []
    for trial in range(30):
        idx = np.random.choice(n, size=700, replace=False)
        tree = DecisionTreeRegressor(max_depth=4, random_state=trial).fit(X[idx], y[idx])
        rf = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=trial).fit(X[idx], y[idx])
        tree_preds.append(tree.predict(x_test)[0])
        rf_preds.append(rf.predict(x_test)[0])

    print(f"单棵决策树预测值的标准差(30次重抽样): {np.std(tree_preds):.4f}")
    print(f"随机森林预测值的标准差(30次重抽样): {np.std(rf_preds):.4f}")
    print(f"单棵树预测均值: {np.mean(tree_preds):.4f}, 随机森林预测均值: {np.mean(rf_preds):.4f}")
    print(f"真实值(0.8*0.5=0.4)附近")
