# 第3章正文代码清单
from statsmodels.tsa.stattools import adfuller

# autolag='AIC' 对应正文中按信息准则自动选择 p* 的做法
adf_stat, adf_p, used_lag, nobs, crit_values, icbest = adfuller(
    log_return, autolag='AIC', maxlag=20
)
print(f"AIC自动选择的滞后阶数: {used_lag}")
print(f"对应ADF统计量: {adf_stat:.4f}, p值: {adf_p:.4f}")
