"""
用途：第 6 章多模态时间对齐泄露演示。
   设计：日频价格 + 每 63 个交易日更新一次的季度财务信号，真实公布滞后
   20 个交易日；真实经济效应从季度结束就开始影响股价（投资者暂不知情）。
   本文件采用验证成功的设计；另一版设计中
   泄露特征反而表现更差（正确对齐 R^2=0.00093，泄露 0.00001），
   未采用。
预期复现结果（实测）：正确对齐（按公布日）样本内 R^2 = 0.28163；
   错误对齐（按季度结束日，提前 20 个交易日）R^2 = 0.76356；虚高 2.71 倍。
   注意：此处为样本内 R^2（本书  亦为样本内口径）。
"""


import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv('case_ohlcv.csv')
n = len(df)
log_ret = df['log_ret'].values

np.random.seed(7)
quarter_len = 63
publish_lag = 20

n_quarters = n // quarter_len + 2
quarterly_signal = np.random.normal(0, 1, n_quarters)

# 真实机制：公司基本面从季度结束时就已经真实存在并影响股价(即使投资者尚不知情)
# 这模拟了"真实价值驱动因素在数据上可能与未来财报数字相关"的现象
true_effect = np.zeros(n)
for q in range(n_quarters):
    quarter_end = q * quarter_len
    next_quarter_end = (q+1) * quarter_len
    if quarter_end < n:
        true_effect[quarter_end:min(next_quarter_end, n)] = 0.02 * quarterly_signal[q]
y = true_effect + log_ret*0.3 + np.random.normal(0, 0.01, n)  # 叠加真实噪声收益率

# 正确对齐：只有公布之后才能使用该季度数字(t_available=publish_day)
correct_feature = np.full(n, np.nan)
for q in range(n_quarters):
    publish_day = q * quarter_len + publish_lag
    next_publish_day = (q+1) * quarter_len + publish_lag
    if publish_day < n:
        correct_feature[publish_day:min(next_publish_day, n)] = quarterly_signal[q]

# 错误对齐：按季度结束日直接标注该季度数字(提前publish_lag天使用尚未公布的信息)
leaky_feature = np.full(n, np.nan)
for q in range(n_quarters):
    quarter_end = q * quarter_len
    next_quarter_end = (q+1) * quarter_len
    if quarter_end < n:
        leaky_feature[quarter_end:min(next_quarter_end, n)] = quarterly_signal[q]

valid = ~np.isnan(correct_feature) & ~np.isnan(leaky_feature)
r2_correct = LinearRegression().fit(correct_feature[valid].reshape(-1,1), y[valid]).score(correct_feature[valid].reshape(-1,1), y[valid])
r2_leaky = LinearRegression().fit(leaky_feature[valid].reshape(-1,1), y[valid]).score(leaky_feature[valid].reshape(-1,1), y[valid])

print(f"正确对齐(t_available=公布日)的样本内R^2: {r2_correct:.5f}")
print(f"错误对齐(按季度结束日,提前{publish_lag}个交易日泄漏)的样本内R^2: {r2_leaky:.5f}")
print(f"泄漏导致的R^2虚高倍数: {r2_leaky/r2_correct:.2f}倍" if r2_correct>0 else "")
