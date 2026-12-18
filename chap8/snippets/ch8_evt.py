# 第8章正文代码清单
def fit_gpd(loss, k):          # 最大的k个损失为超额样本
    srt = np.sort(loss)
    u = srt[-k - 1]
    xi, _, psi = stats.genpareto.fit(srt[-k:] - u, floc=0)
    return u, xi, psi

def pot_var_es(u, xi, psi, frac, p):     # frac = N_u / N
    var = u + psi / xi * ((frac / p) ** xi - 1)
    return var, (var + psi - xi * u) / (1 - xi)
