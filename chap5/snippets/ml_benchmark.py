# 第5章正文代码清单
bench_pred = np.array([r[:train_n+i].mean() for i in range(len(r_test))])  # 历史均值基准
model_pred = Ridge(alpha=1.0).fit(X_train, y_train).predict(X_test)         # 候选模型

R2_oos = 1 - np.sum((y_true-model_pred)**2) / np.sum((y_true-bench_pred)**2)  # 样本外R^2
