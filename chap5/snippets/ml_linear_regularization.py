# 第5章正文代码清单
for trial in range(20):
    idx = np.random.choice(n, size=150, replace=False)
    ols = LinearRegression().fit(X[idx], y[idx])
    ridge = Ridge(alpha=5.0).fit(X[idx], y[idx])
    # 分别记录每次重抽样得到的系数
