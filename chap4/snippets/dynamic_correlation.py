# 第4章正文代码清单
# 滚动窗口相关性 (W=60)
roll_corr = df['X'].rolling(60).corr(df['Y'])

# 指数加权相关性 (lambda=0.94，RiskMetrics经典参数)
ewm_corr = df['X'].ewm(alpha=1-0.94).corr(df['Y'])
