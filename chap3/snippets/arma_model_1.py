# 第3章正文代码清单
from statsmodels.tsa.arima.model import ARIMA

# order=(1,0,1) 对应ARMA(1,1)：1阶AR、无差分、1阶MA
model = ARIMA(r, order=(1, 0, 1)).fit()
print(model.params)  # [phi, theta, sigma^2] 估计值（含常数项时另有c）
