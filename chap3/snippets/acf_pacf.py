# 第3章正文代码清单
from statsmodels.tsa.stattools import acf

# 计算样本ACF及其近似置信区间：rho_hat_k ± z_(alpha/2)/sqrt(T)
rho_hat, confint = acf(log_return, nlags=10, alpha=0.05, fft=False)
for k in range(1, 6):
    lower, upper = confint[k]
    print(f"lag={k}: rho_hat={rho_hat[k]:.4f}, 95%置信区间=({lower:.4f}, {upper:.4f})")
