# 第4章正文代码清单
from statsmodels.tsa.vector_ar.vecm import VECM

vecm = VECM(df, k_ar_diff=1, coint_rank=1, deterministic='co')
res = vecm.fit()
print(res.beta)           # 协整向量
print(res.alpha, res.tvalues_alpha)   # 调整系数及其t值
print(res.gamma)          # 短期动态系数Gamma_1
