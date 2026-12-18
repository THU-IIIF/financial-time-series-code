# 第5章正文代码清单
retrain_freq = 20
for i, t in enumerate(range(t0, N)):
    if i % retrain_freq == 0:
        X_train, y_train = X[:t], y[:t]
        tree_model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20).fit(X_train, y_train)
        rf_model   = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=10).fit(X_train, y_train)
        xgb_model  = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.03,
                                        subsample=0.8, colsample_bytree=0.8).fit(X_train, y_train)
    # 用当前模型预测第t个样本外交易日
