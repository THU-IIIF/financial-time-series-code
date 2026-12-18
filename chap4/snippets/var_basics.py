# 第4章正文代码清单
from statsmodels.tsa.api import VAR

# df为包含两列(如Y1, Y2)的DataFrame
model = VAR(df)
res = model.fit(1)          # 拟合VAR(1)
print(res.coefs[0])         # 对应正文中的A_1系数矩阵估计值
# res.coefs[0][0,1] 即非对角元素a_12，描述Y2滞后一期对Y1当期的影响
