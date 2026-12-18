# 第5章正文代码清单
models = {
    'Ridge回归': Ridge(alpha=1.0),
    '决策树': DecisionTreeRegressor(max_depth=4),
    '随机森林': RandomForestRegressor(n_estimators=200, max_depth=4),
    'SVR(RBF核)': SVR(kernel='rbf', C=1.0, gamma='scale'),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3),
}
