# 第5章正文代码清单
model = GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=3)
model.fit(X_train, y_train)
val_losses = [np.mean((y_val - pred)**2) for pred in model.staged_predict(X_val)]
best_M = np.argmin(val_losses) + 1   # 对应Boosting加性模型中弱学习器数量M的最优取值
