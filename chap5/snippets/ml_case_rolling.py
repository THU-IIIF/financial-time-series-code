# 第5章正文代码清单
preds = {'Ridge': ..., 'Tree': ..., 'RF': ..., 'XGB': ...}   # 加载已保存的真实预测结果
corr_mat = np.corrcoef([preds[m] for m in preds])             # 对应rho_ij的定义
