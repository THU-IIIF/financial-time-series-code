"""
用途：第 7 章 ACD 模型例子。
设定：真实参数 OMEGA, ALPHA, BETA, K = 0.10, 0.10, 0.85, 0.8（长期均值持续
   时间 2 秒）；Weibull 创新，lam=1/gamma(1+1/K)，burn-in 500；
   指数 QML（Nelder-Mead，maxiter 4000）与 Weibull MLE（maxiter 6000）；
   诊断用 Ljung-Box 与 ACF；另有 10 条独立序列的重复实验。
预期复现结果（实测，单序列）：
   指数 QML：omega=0.1108，alpha=0.1036，beta=0.8389，alpha+beta=0.9425，
   对数似然 -31805.2；Weibull：omega=0.1074，alpha=0.1027，beta=0.8415，
   k=0.8027，对数似然 -30910.1，LR=1790.2。
   样本均值持续时间 1.9329 秒，模型隐含均值 1.9259 秒；原始持续时间
   Ljung-Box Q(20)=5828.7，ACF1=0.169；标准化残差 Q(20)=9.1（p=0.982），
   残差平方 Q(20)=10.4（p=0.96）；残差标准差/均值 1.263（指数理论 1，
   k=0.8 的 Weibull 理论 1.26）；冲击半衰期约 11.7 笔。
   样本外：ACD MSE 6.9154 vs 均值 7.7577 vs 滚动 10 笔均值 7.2193，
   R^2 vs 均值：ACD 0.1086，滚动 10 笔 0.0694。
   10 条独立序列重复：指数 QML 估计均值 [omega 0.0975, alpha 0.0993, beta 0.8515]，
   标准差 [0.0087, 0.0038, 0.0069]（本书中 alpha 均值 0.099、SD 0.004，
   beta 均值 0.852、SD 0.007）；Weibull 均值 [0.0975, 0.0994, 0.8515, k 0.7995]。
   与本书  一致。
注意：似然用 Python 循环逐点计算，单序列约数分钟，10 序列重复实验更慢。
"""


"""ACD(1,1)：模拟、指数QML与Weibull极大似然估计、诊断与样本外持续期预测"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, gamma
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

OMEGA, ALPHA, BETA, K = 0.10, 0.10, 0.85, 0.8     # 真实参数；长期平均持续期=2秒


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    lam = 1.0 / gamma(1 + 1 / K)                   # Weibull尺度，使E(eps)=1
    eps = lam * rng.weibull(K, size=n + 500)
    x = np.empty(n + 500); psi = np.empty(n + 500)
    psi[0] = OMEGA / (1 - ALPHA - BETA); x[0] = psi[0] * eps[0]
    for i in range(1, n + 500):
        psi[i] = OMEGA + ALPHA * x[i-1] + BETA * psi[i-1]
        x[i] = psi[i] * eps[i]
    return x[500:], psi[500:]


def psi_path(theta, x):
    w, a, b = theta
    psi = np.empty(len(x)); psi[0] = x.mean()
    for i in range(1, len(x)):
        psi[i] = w + a * x[i-1] + b * psi[i-1]
    return psi


def nll_exp(theta, x):
    w, a, b = theta
    if w <= 0 or a < 0 or b < 0 or a + b >= 0.999:
        return 1e10
    psi = psi_path(theta, x)
    return np.sum(np.log(psi) + x / psi)


def nll_weib(par, x):
    w, a, b, k = par
    if w <= 0 or a < 0 or b < 0 or a + b >= 0.999 or k <= 0.05:
        return 1e10
    psi = psi_path((w, a, b), x)
    g = np.exp(gammaln(1 + 1 / k))
    z = g * x / psi
    return -np.sum(np.log(k) - np.log(x) + k * np.log(z) - z ** k)


def fit(x):
    r1 = minimize(nll_exp, [0.05, 0.05, 0.9], args=(x,), method='Nelder-Mead',
                  options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6))
    r2 = minimize(nll_weib, list(r1.x) + [1.0], args=(x,), method='Nelder-Mead',
                  options=dict(maxiter=6000, xatol=1e-6, fatol=1e-6))
    return r1, r2


if __name__ == '__main__':
    # (1) 一条样本的完整分析
    x, psi_true = simulate(20000, seed=0)
    r1, r2 = fit(x)
    print('exp-QML  w,a,b =', r1.x.round(4), ' a+b =', round(r1.x[1] + r1.x[2], 4), ' LL=', round(-r1.fun, 1))
    print('Weibull  w,a,b,k =', r2.x.round(4), ' LL=', round(-r2.fun, 1), ' LR=', round(2 * (r1.fun - r2.fun), 1))
    psi_hat = psi_path(r1.x, x); e = x / psi_hat
    print('mean x', x.mean().round(4), ' implied mean', round(r1.x[0] / (1 - r1.x[1] - r1.x[2]), 4))
    for name, s in (('x', x), ('eps_hat', e)):
        lb = acorr_ljungbox(s, lags=[20], return_df=True)
        print(name, 'LB Q(20)=%.1f p=%.3g' % (lb.lb_stat.iloc[0], lb.lb_pvalue.iloc[0]),
              ' ACF1..5', acf(s, nlags=5)[1:].round(3), ' sd/mean=%.3f' % (s.std() / s.mean()))
    lb2 = acorr_ljungbox(e ** 2, lags=[20], return_df=True)
    print('eps_hat^2 LB Q(20)=%.1f p=%.3g' % (lb2.lb_stat.iloc[0], lb2.lb_pvalue.iloc[0]))
    print('ACF x lags 1-20', acf(x, nlags=20)[1:].round(3).tolist())
    print('ACF e lags 1-20', acf(e, nlags=20)[1:].round(3).tolist())
    print('half-life (events) = %.1f' % (np.log(0.5) / np.log(r1.x[1] + r1.x[2])))

    # (2) 样本外持续期预测：前一半估计，后一半一步预测
    n = len(x); h = n // 2
    rtr, _ = fit(x[:h])
    psi_all = psi_path(rtr.x, x)
    xt = x[h:]; ps = psi_all[h:]
    mean_fc = np.full(len(xt), x[:h].mean())
    roll10 = np.array([x[h + j - 10:h + j].mean() for j in range(len(xt))])
    mse = lambda f: np.mean((xt - f) ** 2)
    print('OOS MSE  ACD %.4f  mean %.4f  roll10 %.4f' % (mse(ps), mse(mean_fc), mse(roll10)))
    print('OOS R2 vs mean: ACD %.4f  roll10 %.4f' % (1 - mse(ps) / mse(mean_fc), 1 - mse(roll10) / mse(mean_fc)))
    q = np.quantile(ps, [0.2, 0.8])
    print('realized mean x | psi_hat lowest 20%%: %.3f  highest 20%%: %.3f' % (xt[ps <= q[0]].mean(), xt[ps >= q[1]].mean()))

    # (3) 稳健性：10条独立样本
    est = []
    for s in range(1, 11):
        xs, _ = simulate(20000, seed=s)
        a, b = fit(xs)
        est.append(list(a.x) + list(b.x))
    est = np.array(est)
    print('10 reps exp-QML mean', est[:, :3].mean(0).round(4), 'sd', est[:, :3].std(0, ddof=1).round(4))
    print('10 reps Weibull mean', est[:, 3:].mean(0).round(4), 'sd', est[:, 3:].std(0, ddof=1).round(4))
