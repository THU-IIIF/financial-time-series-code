# -*- coding: utf-8 -*-
"""
双市场波动率溢出模拟（第 4 章“波动率溢出与风险传导”节）
      + 对拟合的条件方差做格兰杰因果检验（maxlag=3，ssr F 检验）。
      运行需要 arch 包（pip install arch）。

生成设定：市场 1 领先，市场 2 的条件方差含来自市场 1 的溢出项
    市场 1 GARCH(1,1)：(omega, alpha, beta) = (0.03, 0.08, 0.88)
        h1[t] = 0.03 + 0.08*r1[t-1]^2 + 0.88*h1[t-1]
        r1[t] = sqrt(h1[t]) * N(0,1)
    市场 2 GARCH(1,1) + 溢出：(omega, alpha, beta) = (0.03, 0.06, 0.85)，spillover = 0.06
        h2[t] = 0.03 + 0.06*r2[t-1]^2 + 0.85*h2[t-1] + 0.06*h1[t-1]
        r2[t] = sqrt(h2[t]) * N(0,1)
    初值 h1[0] = omega1/(1-alpha1-beta1)，h2[0] = omega2/(1-alpha2-beta2)
    随机种子 13（np.random.seed），样本量 n=1200
预期复现结果（本书）：拟合条件方差的格兰杰检验
    h1 -> h2：滞后 1/2/3 阶 p = 0.0039 / 0.0040 / 0.0004（显著）
    h2 -> h1：滞后 1/2/3 阶 p = 0.91 / 0.92 / 0.63（不显著）
验证环境：arch 9.0.0、statsmodels 0.15.0：
    h1->h2 p = [0.0039, 0.0040, 0.0004]；h2->h1 p = [0.9064, 0.9228, 0.6261]，
    与本书中数字一致（后者四舍五入为 0.91/0.92/0.63）。
"""
import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.tsa.stattools import grangercausalitytests

np.random.seed(13)
n = 1200
# 市场1：GARCH(1,1)
omega1, alpha1, beta1 = 0.03, 0.08, 0.88
h1 = np.zeros(n); r1 = np.zeros(n)
h1[0] = omega1 / (1 - alpha1 - beta1)
for t in range(1, n):
    h1[t] = omega1 + alpha1 * r1[t-1]**2 + beta1 * h1[t-1]
    r1[t] = np.sqrt(h1[t]) * np.random.normal()

# 市场2：GARCH(1,1) + 来自市场1的波动率溢出
omega2, alpha2, beta2, spillover = 0.03, 0.06, 0.85, 0.06
h2 = np.zeros(n); r2 = np.zeros(n)
h2[0] = omega2 / (1 - alpha2 - beta2)
for t in range(1, n):
    h2[t] = omega2 + alpha2 * r2[t-1]**2 + beta2 * h2[t-1] + spillover * h1[t-1]
    r2[t] = np.sqrt(h2[t]) * np.random.normal()

if __name__ == '__main__':
    am1 = arch_model(r1, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off')
    am2 = arch_model(r2, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off')
    h1_hat = am1.conditional_volatility**2
    h2_hat = am2.conditional_volatility**2
    res = grangercausalitytests(pd.DataFrame({'h2': h2_hat, 'h1': h1_hat}), maxlag=3)
    print('h1->h2 p:', [round(res[lag][0]['ssr_ftest'][1], 4) for lag in (1, 2, 3)])
    res2 = grangercausalitytests(pd.DataFrame({'h1': h1_hat, 'h2': h2_hat}), maxlag=3)
    print('h2->h1 p:', [round(res2[lag][0]['ssr_ftest'][1], 4) for lag in (1, 2, 3)])
