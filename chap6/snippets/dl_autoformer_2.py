# 第6章正文代码清单
acf_vals = acf(log_ret, nlags=60, fft=True)
ci = 1.96/np.sqrt(n)   # 95%置信区间边界
top5_lags = np.argsort(-np.abs(acf_vals[1:]))[:5] + 1
