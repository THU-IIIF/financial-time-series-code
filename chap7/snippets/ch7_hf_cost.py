# 第7章正文代码清单
pred = beta * z[half:]                    # 持有期收益预测
round_trip = 2 * side_est                 # 往返成本估计
for i, p in enumerate(pred):
    if rule == "threshold":               # 不足成本则空仓
        prev = np.sign(p) if abs(p) > round_trip[i] else 0.0
    elif rule == "band":                  # 不交易区间
        if abs(p) > round_trip[i]:
            prev = np.sign(p)             # 否则保持原仓位
    w[i] = prev
net = w * fwd - side * np.abs(np.diff(np.r_[0.0, w]))
