# 第8章正文代码清单
def rolling_zscore(p1, p2, window):
    # 每个t只用(t-window, t]的数据回归p1对p2
    for t in range(window - 1, len(p1)):
        y, x = p1[t-window+1:t+1], p2[t-window+1:t+1]
        b, a = np.polyfit(x, y, 1)
        resid = y - a - b * x
        beta[t], z[t] = b, resid[-1] / resid.std(ddof=2)
    return beta, z
