# 第7章正文代码清单
r1 = mu + sigma1 * rng.normal(size=250)   # 低波动期，sigma1=0.010
r2 = mu + sigma2 * rng.normal(size=250)   # 高波动期，sigma2=0.040
M = logP[t] - logP[t-L]                    # 原始动量（本书公式）
sigma_t = window_ret.std()                 # 滚动已实现波动率
Mstar = M / (sigma_t + eps)                # 波动率调整动量（本书公式）
