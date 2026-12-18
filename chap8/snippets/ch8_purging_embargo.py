# 第8章正文代码清单
def purged_kfold(n, n_folds, h, embargo=0):
    idx = np.arange(n)
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):  # 验证块[a,b)
        before = idx <= a - h              # 前侧清除
        after = idx >= b + h - 1 + embargo # 后侧清除并隔离
        yield idx[before | after], idx[a:b]
