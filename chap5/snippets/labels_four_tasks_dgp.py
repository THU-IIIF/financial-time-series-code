# -*- coding: utf-8 -*-
"""
同一组模拟价格序列构造四种预测标签（第 5 章“预测标签与投资目标”节）

生成设定：P = 100 * exp(cumsum(N(0.0005, 0.012)))，随机种子 7，n=30
    h=5：y_price = P_{t+5}；y_return = log P_{t+5} - log P_t；
    y_direction = 1[y_return > 0]；y_RV = sum_{i=1..5} r_{t+i}^2（实现波动率）
预期复现结果（本书）：第 0 期价格 102.10，对应 y_price=101.36、
    y_return=-0.0072、y_direction=0（下跌）、y_RV=0.0001。
验证结果：102.10 / 101.36 / -0.0072 / 0 / 0.0001，逐位一致。
"""
import numpy as np
import pandas as pd

np.random.seed(7)
n = 30
P = 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.012, n)))
df = pd.DataFrame({'P': P})

h = 5
df['r_log'] = np.log(df['P']).diff()                                  # 单期对数收益率
df['y_price_h']     = df['P'].shift(-h)                               # 价格预测目标 P_{t+h}
df['y_return_h']    = np.log(df['P'].shift(-h)) - np.log(df['P'])     # h期对数收益率 r_{t,t+h}
df['y_direction_h']  = (df['y_return_h'] > 0).astype(int)              # 方向标签，对应正文中的分类目标定义
r_future_sq = df['r_log'].shift(-1)**2
df['y_rv_h'] = r_future_sq[::-1].rolling(h).sum()[::-1]                # 实现波动率 RV_{t,h}

if __name__ == '__main__':
    print(df[['P', 'y_price_h', 'y_return_h', 'y_direction_h', 'y_rv_h']].head(10).round(4))
