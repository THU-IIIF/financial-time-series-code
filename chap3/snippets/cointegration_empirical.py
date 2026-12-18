# 第3章正文代码清单
import numpy as np

np.random.seed(11)
n = 1500
beta_true, c_true = 1.0, 0.02
lambda_s_true, lambda_f_true = 0.12, -0.02  # 现货显著调整，期货几乎不调整
b1_true = 0.10  # 期货滞后收益率对现货有额外预测力

s, f = np.zeros(n), np.zeros(n)
s[0], f[0] = 4.0, 4.0 + c_true
for t in range(1, n):
    EC_prev = f[t-1] - c_true - beta_true*s[t-1]
    common_shock = np.random.normal(0, 0.01)
    ds = lambda_s_true*EC_prev + b1_true*(f[t-1]-f[t-2] if t>=2 else 0) \
         + common_shock + np.random.normal(0, 0.006)
    df_ = lambda_f_true*EC_prev + common_shock + np.random.normal(0, 0.008)
    s[t], f[t] = s[t-1]+ds, f[t-1]+df_
