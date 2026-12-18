# 第7章正文代码清单
# F: 季节调整后的特征; Srv: 滚动季节基准; k: 步长
X = np.column_stack([np.ones(T), F['rv0'], F['rv6'],
        F['rv48'], F['lN'], F['lS'], F['lsp']])
tgt = np.r_[lrv[k:], [np.nan]*k]   # t+k区间对数RV
add = np.r_[Srv[k:], [np.nan]*k]   # 目标区间季节基准
b = np.linalg.lstsq(X[tr], (tgt-add)[tr], rcond=None)[0]
pred = X @ b + add                 # 乘回季节成分
