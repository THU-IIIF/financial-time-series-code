"""
用途：第 7 章因子交互玩具例子。
设定：np.random.seed(11)；n=500；value、quality ~ N(0,1) 独立；
   真实信号完全由交互项驱动：true_signal = -0.6*value*quality；
   r = 0.02*true_signal + 0.01*noise。
   线性模型不含交互项；回归树 max_depth=3, min_samples_leaf=30。
预期复现结果（实测）：线性模型 RankIC = 0.018，系数 [-0.0004, -0.0001]，
   截距 0.00025；回归树 RankIC = 0.570。
"""


import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

np.random.seed(11)
n = 500
value = np.random.normal(0, 1, n)     # 估值因子（低估值=负号方向更好，这里直接用标准化值）
quality = np.random.normal(0, 1, n)   # 盈利质量因子

# 真实收益生成机制：只有当"低估值"且"高质量"同时成立时，价值因子才有效
# 即收益依赖 value * quality 的交互项，而非二者的线性加总
noise = np.random.normal(0, 1.0, n)
true_signal = -0.6 * value * quality   # value越低、quality越高，signal越大
r = 0.02 * true_signal + 0.01 * noise  # 真实未来收益（弱信号+噪声，符合真实市场特征）

X = np.column_stack([value, quality])

# 线性模型（无交互项）
lin = LinearRegression().fit(X, r)
pred_lin = lin.predict(X)

# 浅层回归树（可自动捕捉交互）
tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=30, random_state=0).fit(X, r)
pred_tree = tree.predict(X)

ic_lin, _ = spearmanr(pred_lin, r)
ic_tree, _ = spearmanr(pred_tree, r)
print(f"线性模型(无交互项)  RankIC = {ic_lin:.3f}")
print(f"回归树(深度3)       RankIC = {ic_tree:.3f}")
print("线性模型系数:", np.round(lin.coef_,4), "截距:", round(lin.intercept_,5))
