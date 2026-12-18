# 第7章正文代码清单
x = np.random.normal(1.0, 0.15, 30)
x[0] = 25.0                       # 极端异常值
z_raw = (x - x.mean()) / x.std()  # 直接标准化

lo, hi = np.quantile(x, 0.05), np.quantile(x, 0.95)
x_wins = np.clip(x, lo, hi)       # 先按5%/95%分位截尾
z_wins = (x_wins - x_wins.mean()) / x_wins.std()
