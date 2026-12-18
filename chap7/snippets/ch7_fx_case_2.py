# 第7章正文代码清单
for start in range(first_test_day, n_days, refit_every):
    t0 = start * bins_per_day             # 本轮首个预测时点
    train = (valid & (day >= start - train_days)
             & (np.arange(T) < t0 - h))   # 剔除目标未实现的样本
    test = valid & (day >= start) & (day < start + refit_every)
    model = make_model(kind).fit(X[train], y[train] - offset[train])
    pred[test] = model.predict(X[test]) + offset[test]
