# 第8章正文代码清单
dw = np.abs(np.diff(w, axis=0))            # 每日权重变动 (T, N)
part = capital * dw / adv                  # 参与率
linear = cost * dw.sum(axis=1)             # 比例成本
impact = (dw * eta * sigma * np.sqrt(part)).sum(axis=1)
net = (w[1:] * ret).sum(axis=1) - linear - impact
