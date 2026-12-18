# 第5章正文代码清单
models = {
    '单棵决策树': DecisionTreeRegressor(max_depth=4),
    '随机森林': RandomForestRegressor(n_estimators=200, max_depth=4),
    'AdaBoost': AdaBoostRegressor(n_estimators=100),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3),
}
