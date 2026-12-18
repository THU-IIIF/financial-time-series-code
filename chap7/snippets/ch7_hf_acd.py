# 第7章正文代码清单
def nll_exp(theta, x):     # 负对数似然
    w, a, b = theta
    if w <= 0 or a < 0 or b < 0 or a + b >= 0.999:
        return 1e10        # 参数约束
    psi = np.empty(len(x)); psi[0] = x.mean()
    for i in range(1, len(x)):
        psi[i] = w + a*x[i-1] + b*psi[i-1]
    return np.sum(np.log(psi) + x/psi)

res = minimize(nll_exp, [0.05, 0.05, 0.9],
               args=(x,), method='Nelder-Mead')
