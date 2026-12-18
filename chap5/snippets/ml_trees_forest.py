# 第5章正文代码清单
for trial in range(30):
    idx = np.random.choice(n, size=700, replace=False)
    tree = DecisionTreeRegressor(max_depth=4, random_state=trial).fit(X[idx], y[idx])
    rf = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=trial).fit(X[idx], y[idx])
    # 分别记录对同一测试点x_test的预测值
