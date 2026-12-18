# 第4章正文代码清单
L1 = (actual[:,0] - preds_var[:,0])**2      # VAR模型的平方损失
L2 = (actual[:,0] - preds_naive[:,0])**2    # 朴素模型的平方损失
d = L1 - L2
DM_stat = d.mean() / np.sqrt(d.var(ddof=1) / len(d))   # 对应正文中的DM统计量公式
