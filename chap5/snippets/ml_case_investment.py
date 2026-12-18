# 第5章正文代码清单
for name, pred in preds.items():
    s = (pred > 0).astype(float)               # 方向信号，对应s_t的定义
    gross_ret = s * y_true
    turnover = np.abs(s - np.roll(s, 1))         # 对应Turnover_t
    net_ret = gross_ret - c * turnover           # 对应R_t^net
