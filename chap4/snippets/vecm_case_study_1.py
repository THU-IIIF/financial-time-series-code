# 第4章正文代码清单
from statsmodels.tsa.vector_ar.vecm import coint_johansen

jres = coint_johansen(df.values, det_order=0, k_ar_diff=1)
print(jres.lr1)   # 迹检验统计量，对应正文中的迹统计量公式
print(jres.cvt)   # 对应的临界值表
