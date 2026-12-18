# 第8章正文代码清单
def tail_stats(loss, p):
    var = np.quantile(loss, 1 - p)       # 经验VaR
    es = loss[loss >= var].mean()        # 尾部观测的平均
    return var, es
