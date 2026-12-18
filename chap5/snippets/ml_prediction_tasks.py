# 第5章正文代码清单
h = 5
df['r_log'] = np.log(df['P']).diff()                                  # 单期对数收益率
df['y_price_h']     = df['P'].shift(-h)                               # 价格预测目标 P_{t+h}
df['y_return_h']    = np.log(df['P'].shift(-h)) - np.log(df['P'])     # h期对数收益率 r_{t+h}
df['y_direction_h']  = (df['y_return_h'] > 0).astype(int)              # 方向标签，对应正文中的分类目标定义
r_future_sq = df['r_log'].shift(-1)**2
df['y_rv_h'] = r_future_sq[::-1].rolling(h).sum()[::-1]                # 实现波动率 RV_{t,h}
