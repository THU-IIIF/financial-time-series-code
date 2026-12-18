# 第4章正文代码清单
# 排序1：(Y1, Y2)，即认为Y1的信息先于Y2被观察到
res1 = VAR(pd.DataFrame(Y, columns=['Y1', 'Y2'])).fit(1)
irf1 = res1.irf(5)
resp_order1 = irf1.orth_irfs[:, 1, 0]  # Y1结构冲击 -> Y2的响应

# 排序2：(Y2, Y1)，即认为Y2的信息先于Y1被观察到
res2 = VAR(pd.DataFrame(Y[:, [1, 0]], columns=['Y2', 'Y1'])).fit(1)
irf2 = res2.irf(5)
resp_order2 = irf2.orth_irfs[:, 0, 1]  # Y1结构冲击(此时排第二) -> Y2的响应
