# 第5章正文代码清单
r = np.random.normal(0, 1, n)  # 单期收益率完全独立，理论上无自相关
h = 5
y = np.array([r[t+1:t+1+h].sum() for t in range(n-h)])  # h期重叠累计标签
acf_vals = acf(y, nlags=8)
