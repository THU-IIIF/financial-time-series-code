# 第5章正文代码清单
# 递归：只训练一个一步模型
model_1step = LinearRegression().fit(X_train_1step, Y_train_1step)

# 直接：为每个预测步长h单独训练一个模型
direct_models = {h: LinearRegression().fit(X_train_h, Y_train_h) for h in range(1, H+1)}

# 递归预测时，将上一步的预测值作为下一步的输入特征
x_pred = x0
for h in range(1, H+1):
    y_hat = model_1step.predict([[x_pred]])[0]
    x_pred = y_hat   # 用预测值代替真实值，误差可能由此累积
