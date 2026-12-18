# 第7章正文代码清单
for j, t in enumerate(test_idx):
    if j % RETRAIN == 0:
        tr = np.arange(t - H - W, t - H + 1)  # 截止于t-H
        model = make_model(); model.fit(X[tr], y[tr])
    y_hat[t] = model.predict(X[t:t+1])[0]
