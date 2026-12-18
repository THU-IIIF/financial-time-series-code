# 第6章正文代码清单
drift = 0.3 * imbalance_hist[t-1] * tick   # 失衡对下一步中间价的真实影响
mid[t] = mid[t-1] + drift + np.random.normal(0, tick*2)
I_1 = (bid_qty[:,0] - ask_qty[:,0]) / (bid_qty[:,0] + ask_qty[:,0])   # 最优一档订单簿失衡指标
