# 第5章正文代码清单
# 第一步：GARCH(1,1)机制生成波动率聚集的收益率，嵌入状态依赖动量信号
for t in range(1, n):
    h[t] = omega + alpha*eps[t-1]**2 + beta*h[t-1]         # 条件方差递推
    is_high_vol = np.sqrt(h[t]) > np.median(np.sqrt(h[max(0,t-60):t]))
    mu_t = (0.06 if is_high_vol else 0.01) * mom5[t-1]      # 状态依赖的动量系数
    eps[t] = np.sqrt(h[t]) * np.random.standard_t(df=6) / np.sqrt(6/(6-2))
    log_ret[t] = mu_t + eps[t]

# 第二步：由收益率序列生成收盘价，再递推生成开高低价(满足H>=max(O,C), L<=min(O,C))
close = P0 * np.exp(np.cumsum(log_ret))
