# 第4章正文代码清单
res = VECM(df, k_ar_diff=1, coint_rank=1, deterministic='co').fit()
irf = res.irf(30)
resp_XX = irf.irfs[:, 1, 1]  # X结构冲击 -> X的响应
resp_XY = irf.irfs[:, 0, 1]  # X结构冲击 -> Y的响应
