# 第4章正文代码清单
# 原排序(M,R,S)下，R结构冲击对S的当期响应
res1 = VAR(df[['M','R','S']]).fit(1)
resp1 = res1.irf(1).orth_irfs[0, 2, 1]

# 替代排序(R,M,S)下，R排在第一位，其结构冲击定义随之改变
res2 = VAR(df[['R','M','S']]).fit(1)
resp2 = res2.irf(1).orth_irfs[0, 2, 0]
