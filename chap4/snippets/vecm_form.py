# 第4章正文代码清单
Pi = A1 + A2 - np.eye(K)   # 对应正文中Pi的变换公式
Gamma_1 = -A2

# 分别用两种方式递推同一组随机扰动eps，比较结果
Y_var[t]  = A1 @ Y_var[t-1] + A2 @ Y_var[t-2] + eps[t]
dY_t      = Pi @ Y_vecm[t-1] + Gamma_1 @ (Y_vecm[t-1]-Y_vecm[t-2]) + eps[t]
Y_vecm[t] = Y_vecm[t-1] + dY_t
