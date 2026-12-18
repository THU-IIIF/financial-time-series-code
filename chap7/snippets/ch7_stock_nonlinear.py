# 第7章正文代码清单
# 构造收益完全由Value x Quality交互项驱动的合成数据（线性加总部分不含信号）
true_signal = -0.6 * value * quality
r = 0.02 * true_signal + 0.01 * noise

lin  = LinearRegression().fit(X, r)               # 不含交互项
tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=30).fit(X, r)
