# 第3章正文代码清单
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller

# 第一步：OLS回归估计beta（对应正文中的长期均衡关系）
X_const = sm.add_constant(X)
ols_res = sm.OLS(Y, X_const).fit()
resid = ols_res.resid

# 第二步：对回归残差做ADF检验，判断u_t是否平稳
adf_stat, adf_p, *_ = adfuller(resid)
print(f"OLS估计的beta: {ols_res.params[1]:.3f}")
print(f"残差ADF检验: 统计量={adf_stat:.3f}, p值={adf_p:.4f}")

# 也可直接调用statsmodels内置的Engle-Granger协整检验
eg_stat, eg_p, _ = coint(Y, X)
