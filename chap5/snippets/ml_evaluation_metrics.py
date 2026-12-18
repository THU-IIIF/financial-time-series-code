# 第5章正文代码清单
ic = pearsonr(pred, actual_return)[0]        # 普通相关系数
rankic = spearmanr(pred, actual_return)[0]   # 秩相关系数
