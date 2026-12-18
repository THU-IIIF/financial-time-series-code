# 第3章正文代码清单
from statsmodels.stats.diagnostic import acorr_ljungbox

# 对正文给出的Q(m)统计量在多个滞后阶数上联合检验
lb_result = acorr_ljungbox(model.resid, lags=[5, 10], return_df=True)
print(lb_result)  # lb_pvalue较大时，不能拒绝"残差不存在序列相关"的原假设
