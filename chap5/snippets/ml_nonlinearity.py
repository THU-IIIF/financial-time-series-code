# 第5章正文代码清单
# 真实机制：z<=c时 y=0.05*x+noise；z>c时 y=0.8*x+noise（对应正文中的阈值模型）
lin  = LinearRegression().fit(X_train, y_train)              # 只能给出单一固定系数
tree = DecisionTreeRegressor(max_depth=3).fit(X_train, y_train)  # 可自动学习阈值分割
