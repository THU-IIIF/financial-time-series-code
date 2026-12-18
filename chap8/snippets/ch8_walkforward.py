# 第8章正文代码清单
for tau in range(start, n - h, refit):
    test = np.arange(tau, min(tau + refit, n - h))
    end = tau - h + 1         # 正确：标签在s+h时刻实现
    # end = tau               # 错误：混入h-1个未实现标签
    train = np.arange(max(0, end - window), end)
    model = KNeighborsRegressor(n_neighbors=50)
    model.fit(x[train], y[train])
    pred[test] = model.predict(x[test])
