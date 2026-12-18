# 第8章正文代码清单
form = p[start - 252:start]           # 只用形成期
st = formation_stats(form, ii, jj)
by_corr = np.argsort(-st["corr"])[:10]    # 相关系数最高
by_dist = np.argsort(st["ssd"])[:10]      # 距离最小
by_coint = np.argsort(st["df_t"])[:10]    # 统计量最负
# 错误做法：按交易期收益挑选
hindsight = np.argsort(-pnl_trade.sum(0))[:10]
