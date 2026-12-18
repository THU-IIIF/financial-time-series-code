# 第4章正文代码清单
from statsmodels.tsa.vector_ar.vecm import VECM

vecm = VECM(df, k_ar_diff=1, coint_rank=1, deterministic='co')
res = vecm.fit()
print(res.alpha)          # 调整系数 [alpha_Y, alpha_X]
print(res.tvalues_alpha)  # 对应的t值，用于判断弱外生性
