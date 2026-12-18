# 第6章正文代码清单
preds = {"ridge": p_ridge, "tree": p_tree, "rf": p_rf, "xgb": p_xgb}
ens_equal = np.mean(list(preds.values()), axis=0)    # 等权集成
corr = np.corrcoef(np.column_stack(list(preds.values())).T)  # 预测相关性矩阵
