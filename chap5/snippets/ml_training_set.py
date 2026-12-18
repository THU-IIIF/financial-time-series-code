# 第5章正文代码清单
for t in range(eval_start, eval_end):
    # 扩展窗口：使用从头到t-1的全部历史数据
    model_expand = LinearRegression().fit(X_all[:t-1], Y_all[:t-1])
    # 滚动窗口：只使用最近W_roll期数据
    model_roll = LinearRegression().fit(X_all[t-1-W_roll:t-1], Y_all[t-1-W_roll:t-1])
