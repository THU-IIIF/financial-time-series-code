# 第5章正文代码清单
kf = KFold(n_splits=5, shuffle=True, random_state=0)   # 随机K折：可能造成时间泄漏
r2_random_cv = [LinearRegression().fit(X[tr], Y[tr]).score(X[val], Y[val])
                for tr, val in kf.split(X)]

# 时间序列交叉验证：每一折的训练集只包含验证集之前的数据
r2_ts_cv = [LinearRegression().fit(X[:end], Y[:end]).score(X[end:end+fold_size], Y[end:end+fold_size])
            for end in range(fold_size, len(X), fold_size)]
