# 第3章正文代码清单
from statsmodels.tsa.stattools import acf

resid = model.resid
acf_resid  = acf(resid,    nlags=5, fft=False)
acf_resid2 = acf(resid**2, nlags=5, fft=False)
print("残差ACF:", acf_resid[1:4])      # 若已接近零，说明均值动态已被充分描述
print("残差平方ACF:", acf_resid2[1:4])  # 若仍显著，则提示需要进一步的条件方差建模
