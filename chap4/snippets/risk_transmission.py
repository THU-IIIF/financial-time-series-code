# 第4章正文代码清单
from arch import arch_model
from statsmodels.tsa.stattools import grangercausalitytests

# 第一阶段：分别用GARCH(1,1)估计两个市场的条件方差
h1_hat = arch_model(r1, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off').conditional_volatility**2
h2_hat = arch_model(r2, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off').conditional_volatility**2

# 第二阶段：对条件方差序列做格兰杰因果检验
grangercausalitytests(pd.DataFrame({'h2': h2_hat, 'h1': h1_hat}), maxlag=3)  # 检验 h1 -> h2
