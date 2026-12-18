# 第8章正文代码清单
mu = net.mean() * 252                    # 年化净收益
sd = net.std(ddof=1) * np.sqrt(252)      # 年化波动
sharpe = mu / sd
cer = mu - 0.5 * gamma * sd**2           # 确定性等价收益
se_sharpe = np.sqrt((1 + 0.5 * sharpe**2) / years)
