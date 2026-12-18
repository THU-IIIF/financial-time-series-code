# 第5章正文代码清单
# 单变量模型：只用目标自身滞后
model_uni = LinearRegression().fit(X_uni_train, y_uni_train)
rmse_uni = np.sqrt(mean_squared_error(y_uni_test, model_uni.predict(X_uni_test)))

# 多变量模型：目标自身滞后 + 市场滞后
model_multi = LinearRegression().fit(X_multi_train, y_multi_train)
rmse_multi = np.sqrt(mean_squared_error(y_multi_test, model_multi.predict(X_multi_test)))
