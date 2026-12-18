"""
第8章 极值理论与尾部风险：阈值选择、外推能力、条件EVT与尾部依赖（模拟数据）

依赖同目录下的 ch8_var_experiment.py 与 ch8_es_experiment.py。
  A. 独立同分布的t(5)损失（真实形状参数xi=0.2）：不同超额样本数k下GPD形状参数的估计，
     以及Block Maxima的GEV估计；
  B. 极端分位数的外推：历史模拟与POT对VaR(1%)、VaR(0.1%)、ES(1%)的估计误差；
  C. 条件EVT：GARCH(1,1)-t数据上，EWMA波动率加GPD尾部与其他方法的样本外比较；
  D. 尾部依赖：相关系数相同的二元正态与二元t分布的联合极端损失概率。
运行：python ch8_evt_experiment.py   （约2分钟）
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from ch8_es_experiment import es_normal, es_t, tail_stats
from ch8_var_experiment import DAYS, NU, START, ewma_vol, fit_garch, garch_filter, simulate, t_quantile


def fit_gpd(loss: np.ndarray, k: int) -> tuple[float, float, float]:
    """取最大的k个损失作为超额样本，返回阈值u、形状xi与尺度beta的极大似然估计"""
    srt = np.sort(loss)
    u = srt[-k - 1]
    xi, _, beta = stats.genpareto.fit(srt[-k:] - u, floc=0)
    return float(u), float(xi), float(beta)


def pot_var_es(u: float, xi: float, beta: float, tail_frac: float, p: float) -> tuple[float, float]:
    """POT外推：tail_frac=N_u/N为超过阈值的比例"""
    var = u + beta / xi * ((tail_frac / p) ** xi - 1)
    return var, (var + beta - xi * u) / (1 - xi)


def experiment_a(reps: int = 400, n: int = 2500) -> None:
    rng = np.random.default_rng(0)
    ks = (25, 50, 100, 175, 250, 400, 600)
    est = {k: [] for k in ks}
    gev = []
    for _ in range(reps):
        x = -rng.standard_t(NU, n) * np.sqrt((NU - 2) / NU)
        for k in ks:
            est[k].append(fit_gpd(x, k)[1])
        maxima = x[: n // 21 * 21].reshape(-1, 21).max(axis=1)      # 每21日一个区块
        gev.append(-stats.genextreme.fit(maxima)[0])                # scipy的形状参数c = -xi
    print(f"A. GPD形状参数估计（N={n}，真实xi={1 / NU:.2f}，重复{reps}次）：k / 均值 / 标准差 / 10%分位 / 90%分位")
    for k in ks:
        v = np.array(est[k])
        print(f"   k={k:4d} ({k / n:5.1%})  {v.mean():6.3f} {v.std():6.3f} {np.percentile(v, 10):7.3f} {np.percentile(v, 90):7.3f}")
    g = np.array(gev)
    print(f"   Block Maxima（{n // 21}个21日区块）GEV形状参数: 均值 {g.mean():.3f}，标准差 {g.std():.3f}")


def experiment_b(reps: int = 400) -> None:
    rng = np.random.default_rng(1)
    print("\nB. 极端分位数估计的相对偏差 / 相对RMSE（t(5)损失；POT取最大的10%作为超额样本）")
    for n in (1000, 2500):
        k = n // 10
        out = {key: [] for key in ("HS VaR1%", "POT VaR1%", "HS VaR0.1%", "POT VaR0.1%", "HS ES1%", "POT ES1%")}
        for _ in range(reps):
            x = -rng.standard_t(NU, n) * np.sqrt((NU - 2) / NU)
            u, xi, beta = fit_gpd(x, k)
            hv1, he1 = tail_stats(x, 0.01)
            pv1, pe1 = pot_var_es(u, xi, beta, k / n, 0.01)
            values = (hv1, pv1, np.quantile(x, 0.999), pot_var_es(u, xi, beta, k / n, 0.001)[0], he1, pe1)
            for key, value in zip(out, values):
                out[key].append(value)
        truth = {"VaR1%": -t_quantile(0.01, NU), "VaR0.1%": -t_quantile(0.001, NU), "ES1%": es_t(0.01, NU)}
        print(f"   N={n}")
        for key, v in out.items():
            t = truth[key.split()[1]]
            v = np.array(v)
            print(f"     {key:12s} 偏差 {v.mean() / t - 1:+.3f}  RMSE {np.sqrt(np.mean((v - t) ** 2)) / t:.3f}")


def experiment_c(seeds: range = range(20)) -> None:
    names = ("HS-1000", "EWMA-正态", "GARCH-t", "过滤HS", "EWMA+GPD", "真实值")
    res = {p: {k: [] for k in names} for p in (0.01, 0.001)}
    es_ratio = {k: [] for k in names}
    for seed in seeds:
        r, sig = simulate(seed)
        n, loss = len(r), -r
        sig_e = ewma_vol(r)
        z = loss / sig_e
        var = {p: {k: np.full(n, np.nan) for k in names} for p in res}
        es1 = {k: np.full(n, np.nan) for k in names}
        g = s2 = gpd = None
        for t in range(START, n):
            if (t - START) % 21 == 0:                              # 每21日重新拟合一次GPD
                gpd = fit_gpd(z[t - 1000:t], 100)
            if (t - START) % DAYS == 0:
                g = fit_garch(r[t - 1000:t], "t")
                s2 = garch_filter(g, r[t - 1000:t])[-1]
            else:
                s2 = g[0] + g[1] * r[t - 1] ** 2 + g[2] * s2
            zw, lw = z[t - 1000:t], loss[t - 1000:t]
            for p in res:
                var[p]["HS-1000"][t] = np.quantile(lw, 1 - p)
                var[p]["EWMA-正态"][t] = -sig_e[t] * stats.norm.ppf(p)
                var[p]["GARCH-t"][t] = -np.sqrt(s2) * t_quantile(p, g[3])
                var[p]["过滤HS"][t] = sig_e[t] * np.quantile(zw, 1 - p)
                var[p]["EWMA+GPD"][t] = sig_e[t] * pot_var_es(*gpd, 0.1, p)[0]
            es1["HS-1000"][t] = tail_stats(lw, 0.01)[1]
            es1["EWMA-正态"][t] = sig_e[t] * es_normal(0.01)
            es1["GARCH-t"][t] = np.sqrt(s2) * es_t(0.01, g[3])
            es1["过滤HS"][t] = sig_e[t] * tail_stats(zw, 0.01)[1]
            es1["EWMA+GPD"][t] = sig_e[t] * pot_var_es(*gpd, 0.1, 0.01)[1]
        for p in res:
            var[p]["真实值"] = -sig * t_quantile(p, NU)
        es1["真实值"] = sig * es_t(0.01, NU)
        y = loss[START:]
        for p in res:
            truth = var[p]["真实值"][START:]
            for k in names:
                v = var[p][k][START:]
                res[p][k].append(((y > v).mean(), np.sqrt(np.mean((v - truth) ** 2))))
        for k in names:
            hit = y > var[0.01][k][START:]
            es_ratio[k].append(y[hit].mean() / es1[k][START:][hit].mean())
    print(f"\nC. 条件EVT（{len(seeds)}个种子，每个2520个样本外交易日）")
    print(f"   {'方法':10s}{'1%突破率%':>10s}{'RMSE%':>8s}{'0.1%突破率%':>12s}{'RMSE%':>8s}{'1%:损失/ES':>12s}")
    for k in names:
        a, b = np.mean(res[0.01][k], axis=0), np.mean(res[0.001][k], axis=0)
        print(f"   {k:10s}{100 * a[0]:10.2f}{100 * a[1]:8.3f}{100 * b[0]:12.3f}{100 * b[1]:8.3f}{np.mean(es_ratio[k]):12.3f}")


def experiment_d(n: int = 4_000_000, rho: float = 0.5, nu: float = 4.0) -> None:
    rng = np.random.default_rng(2)
    chol = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    g = rng.standard_normal((n, 2)) @ chol.T
    t = g / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
    print(f"\nD. 尾部依赖：相关系数{rho}，P(L2超过其q分位数 | L1超过其q分位数)")
    for q in (0.95, 0.99, 0.999):
        row = f"   q={q:<6}"
        for name, x in (("二元正态", g), (f"二元t({nu:.0f})", t)):
            a, b = x[:, 0] > np.quantile(x[:, 0], q), x[:, 1] > np.quantile(x[:, 1], q)
            row += f"  {name}: {np.mean(a & b) / np.mean(a):.3f}"
        print(row + f"  独立时: {1 - q:.3f}")
    lam = 2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)
    print(f"   t分布的理论尾部依赖系数: {lam:.3f}；正态分布为0")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
    experiment_d()
