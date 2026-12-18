# 第3章正文代码清单
from statsmodels.tsa.arima.model import ARIMA

# order=(0,0,1) 对应纯MA(1)模型，无AR项、无差分
model = ARIMA(r, order=(0, 0, 1)).fit()
print(model.params)    # [mu, theta, sigma^2] 估计值
print(model.pvalues)

# 检验可逆性：MA特征多项式的根是否位于单位圆外（对应正文|theta|<1的条件）
ma_roots = model.maroots
print("MA多项式的根:", ma_roots, "| 模长:", abs(ma_roots))
