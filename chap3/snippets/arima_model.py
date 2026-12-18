# 第3章正文代码清单
from statsmodels.tsa.arima.model import ARIMA

# order=(1,1,1) 对应ARIMA(1,1,1)：直接对未差分的log_price序列拟合，
# 内部自动完成d=1阶差分，等价于先手动差分再拟合ARMA(1,1)
model = ARIMA(log_price, order=(1, 1, 1)).fit()
print(model.params)
print(model.summary().tables[0])
