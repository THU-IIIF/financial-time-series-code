# 第5章正文代码清单
predA = 0.15 * (0.3*signal + np.random.normal(0, 0.5, n))   # 保守：整体收缩
predB = 1.00 * (0.3*signal + np.random.normal(0, 1.0, n))   # 激进：不收缩

pos_A, pos_B = np.clip(predA, -1, 1), np.clip(predB, -1, 1)  # 仓位与预测幅度成正比
pnl_A, pnl_B = np.sum(pos_A * R), np.sum(pos_B * R)
