# 第6章正文代码清单
for K in [1, 3, 5, 10]:
    I_K = (bid_qty[:,:K].sum(axis=1) - ask_qty[:,:K].sum(axis=1)) / \
          (bid_qty[:,:K].sum(axis=1) + ask_qty[:,:K].sum(axis=1))
    corr = np.corrcoef(I_K, future_ret)[0,1]
