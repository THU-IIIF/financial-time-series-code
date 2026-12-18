# 第3章正文代码清单
from statsmodels.tsa.stattools import acf

# 对比成交量 V_t 与收益率 r_t 的自相关持续性
acf_v = acf(volume, nlags=10, fft=False)
acf_r = acf(ret, nlags=10, fft=False)
for k in [1, 2, 5, 10]:
    print(f"lag={k}: ACF(V_t)={acf_v[k]:.3f}  ACF(r_t)={acf_r[k]:.3f}")
