# 第3章正文代码清单
from statsmodels.tsa.ar_model import AutoReg

# 对收益率序列拟合AR(5)模型，对应正文的最小二乘估计
model = AutoReg(r, lags=5, old_names=False).fit()
print(model.params)   # 各阶自回归系数估计值
print(model.pvalues)  # 对应的参数显著性p值
