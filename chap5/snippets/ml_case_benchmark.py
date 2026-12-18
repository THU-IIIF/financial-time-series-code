# 第5章正文代码清单
t0 = int(N * 0.7)
for i, t in enumerate(range(t0, N)):
    X_train, y_train = X[:t], y[:t]                     # 扩展窗口T_t={1,...,t-1}
    scaler = StandardScaler().fit(X_train)               # 仅用训练集估计标准化参数
    model = Ridge(alpha=1.0).fit(scaler.transform(X_train), y_train)
    preds_ridge[i] = model.predict(scaler.transform(X[t:t+1]))[0]   # 生成y_hat_{t|t-1}
    preds_hist_mean[i] = y_train.mean()                  # 历史均值基准，用于计算R^2_OOS
