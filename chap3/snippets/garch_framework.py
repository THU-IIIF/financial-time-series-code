# 第3章正文代码清单
from arch import arch_model

# mean='Zero'表示均值方程已另行处理（如已用ARMA提取均值后对残差建模）
am = arch_model(resid, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
res = am.fit(disp='off')
print(res.params)                     # omega, alpha[1], beta[1] 估计值
cond_vol = res.conditional_volatility  # 对应sigma_t，即图中包络带的宽度
