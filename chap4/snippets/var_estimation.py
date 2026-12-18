# 第4章正文代码清单
from statsmodels.tsa.api import VAR

res = VAR(df).fit(1)
print(res.params)     # 对应B_hat：常数项与滞后系数的估计值
print(res.sigma_u)     # 残差协方差矩阵Sigma_hat（对应下文的残差协方差公式）
print(res.nobs)         # 有效样本量T_eff = T - p
