# 第7章正文代码清单
pa = y / x                                   # 当前池价
target = np.clip(pa, (1-PHI)*pe, pe/(1-PHI)) # 推回无套利区间
x_new, y_new = np.sqrt(K/target), np.sqrt(K*target)
dy_arb = np.where(target > pa, y_new - y, 0) # 套利者投入Y买X
dx_arb = np.where(target < pa, x_new - x, 0) # 套利者投入X卖出
fee_arb += PHI/(1-PHI) * (dy_arb + dx_arb*pe)
