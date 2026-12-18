"""
第8章 VaR：三类估计方法的样本外比较（模拟数据）

A. 收益由GARCH(1,1)-t过程生成（真实VaR已知），滚动地做一日VaR的样本外预测，比较：
   历史模拟（250日、1000日窗口）、滚动标准差正态法、EWMA正态法（lambda=0.94）、
   GARCH正态法、GARCH-t法，以及用EWMA波动率过滤的历史模拟；
   报告突破率、平均VaR、相对真实VaR的均方根误差，以及突破之后次日再次突破的比例。
B. 非线性组合：卖出跨式期权组合的一日99% VaR，比较Delta-正态近似与蒙特卡洛完全重估。
运行：python ch8_var_experiment.py   （约1分钟；生成 ch8_var_path.csv）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

DAYS = 252
OMEGA, ALPHA, BETA, NU = 2e-6, 0.08, 0.90, 5.0       # 无条件日波动约1%
START = 1000                                          # 前1000日只用于估计


def t_quantile(p: float, nu: float) -> float:
    """方差标准化为1的t分布的p分位数"""
    return float(stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu))


def simulate(seed: int, n: int = 3520) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.standard_t(NU, n) * np.sqrt((NU - 2) / NU)
    r, sig2 = np.empty(n), np.empty(n)
    sig2[0] = OMEGA / (1 - ALPHA - BETA)
    for t in range(n):
        r[t] = np.sqrt(sig2[t]) * z[t]
        if t + 1 < n:
            sig2[t + 1] = OMEGA + ALPHA * r[t] ** 2 + BETA * sig2[t]
    return r, np.sqrt(sig2)


def ewma_vol(r: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """sigma[t]为只用r[0..t-1]得到的第t日波动率预测"""
    s2 = np.empty(len(r))
    s2[0] = r[:250].var()
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(s2)


def garch_filter(params: np.ndarray, r: np.ndarray) -> np.ndarray:
    omega, alpha, beta = params[:3]
    s2 = np.empty(len(r) + 1)
    s2[0] = r.var()
    for t in range(len(r)):
        s2[t + 1] = omega + alpha * r[t] ** 2 + beta * s2[t]
    return s2                                             # s2[t]对应r[t]，s2[-1]为下一日预测


def fit_garch(r: np.ndarray, dist: str) -> np.ndarray:
    """GARCH(1,1)的极大似然估计；dist为"normal"或"t"（t分布时多估计一个自由度）"""
    def nll(theta: np.ndarray) -> float:
        omega, alpha, beta = np.exp(theta[0]), *(1 / (1 + np.exp(-theta[1:3])))
        if alpha + beta >= 0.9999:
            return 1e10
        s2 = garch_filter(np.array([omega, alpha, beta]), r)[:-1]
        if dist == "normal":
            return float(0.5 * np.sum(np.log(s2) + r ** 2 / s2))
        nu = 2.05 + np.exp(theta[3])
        scale = np.sqrt(s2 * (nu - 2) / nu)
        return float(-np.sum(stats.t.logpdf(r / scale, nu) - np.log(scale)))
    x0 = [np.log(r.var() * 0.05), 0.0 - 2.5, 2.2] + ([np.log(6.0)] if dist == "t" else [])
    res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6})
    th = res.x
    out = [np.exp(th[0]), 1 / (1 + np.exp(-th[1])), 1 / (1 + np.exp(-th[2]))]
    return np.array(out + ([2.05 + np.exp(th[3])] if dist == "t" else []))


def forecast_var(r: np.ndarray, p: float) -> dict[str, np.ndarray]:
    """各方法对第t日（t>=START）损失的VaR预测，只使用r[0..t-1]"""
    n = len(r)
    loss = -r
    out = {k: np.full(n, np.nan) for k in ("HS-250", "HS-1000", "正态-滚动250", "EWMA-正态", "GARCH-正态",
                                           "GARCH-t", "过滤HS")}
    sig_e = ewma_vol(r)
    z_e = r / sig_e                                        # EWMA标准化收益
    g_n = g_t = None
    s2_n = s2_t = None
    for t in range(START, n):
        out["HS-250"][t] = np.quantile(loss[t - 250:t], 1 - p)
        out["HS-1000"][t] = np.quantile(loss[t - 1000:t], 1 - p)
        out["正态-滚动250"][t] = -(r[t - 250:t].mean() + r[t - 250:t].std(ddof=1) * stats.norm.ppf(p))
        out["EWMA-正态"][t] = -sig_e[t] * stats.norm.ppf(p)
        out["过滤HS"][t] = -sig_e[t] * np.quantile(z_e[t - 1000:t], p)
        if (t - START) % DAYS == 0:                        # 每年用此前1000日重新估计一次GARCH
            g_n, g_t = fit_garch(r[t - 1000:t], "normal"), fit_garch(r[t - 1000:t], "t")
            s2_n, s2_t = garch_filter(g_n, r[t - 1000:t])[-1], garch_filter(g_t, r[t - 1000:t])[-1]
        else:
            s2_n = g_n[0] + g_n[1] * r[t - 1] ** 2 + g_n[2] * s2_n
            s2_t = g_t[0] + g_t[1] * r[t - 1] ** 2 + g_t[2] * s2_t
        out["GARCH-正态"][t] = -np.sqrt(s2_n) * stats.norm.ppf(p)
        out["GARCH-t"][t] = -np.sqrt(s2_t) * t_quantile(p, g_t[3])
    return out


def experiment_a(seeds: range = range(20)) -> None:
    for p in (0.05, 0.01):
        rows = {}
        for seed in seeds:
            r, sig = simulate(seed)
            true_var = -sig * t_quantile(p, NU)
            fc = forecast_var(r, p)
            fc["真实VaR"] = true_var
            loss = -r[START:]
            for name, v in fc.items():
                v = v[START:]
                hit = loss > v
                again = hit[1:][hit[:-1]].mean() if hit[:-1].any() else np.nan
                rows.setdefault(name, []).append((hit.mean(), v.mean(), np.sqrt(np.mean((v - true_var[START:]) ** 2)),
                                                  again))
            if seed == 0 and p == 0.01:
                seg = slice(START + 600, START + 1100)
                pd.DataFrame({"loss": -r[seg], "hs": fc["HS-250"][seg], "ewma": fc["过滤HS"][seg],
                              "true": true_var[seg]}).to_csv("ch8_var_path.csv", index=False)
        print(f"\nA. {1 - p:.0%} 一日VaR（{len(seeds)}个种子，每个种子{len(loss)}个样本外交易日）")
        print(f"{'方法':14s}{'突破率%':>8s}{'平均VaR%':>10s}{'RMSE%':>8s}{'突破后次日再突破%':>16s}")
        for name, v in rows.items():
            m = np.nanmean(np.array(v), axis=0)
            print(f"{name:12s}{100 * m[0]:8.2f}{100 * m[1]:10.3f}{100 * m[2]:8.3f}{100 * m[3]:16.2f}")


def bs_price(s: np.ndarray, k: float, tau: float, vol: float, call: bool) -> np.ndarray:
    d1 = (np.log(s / k) + 0.5 * vol ** 2 * tau) / (vol * np.sqrt(tau))
    d2 = d1 - vol * np.sqrt(tau)
    c = s * stats.norm.cdf(d1) - k * stats.norm.cdf(d2)
    return c if call else c - s + k                         # 利率取0


def experiment_b(n_sim: int = 400_000) -> None:
    rng = np.random.default_rng(0)
    s0, k, tau, vol, p = 100.0, 100.0, 21 / DAYS, 0.20, 0.01
    daily = vol / np.sqrt(DAYS)
    value0 = -(bs_price(np.array(s0), k, tau, vol, True) + bs_price(np.array(s0), k, tau, vol, False))
    eps = 1e-3
    delta = (-(bs_price(np.array(s0 + eps), k, tau, vol, True) + bs_price(np.array(s0 + eps), k, tau, vol, False))
             - value0) / eps
    s1 = s0 * np.exp(daily * rng.standard_normal(n_sim) - 0.5 * daily ** 2)
    value1 = -(bs_price(s1, k, tau - 1 / DAYS, vol, True) + bs_price(s1, k, tau - 1 / DAYS, vol, False))
    loss = float(value0) - value1
    var_mc = np.quantile(loss, 1 - p)
    var_delta = abs(float(delta)) * s0 * daily * stats.norm.ppf(1 - p)
    print(f"\nB. 卖出平值跨式组合（S=100，1个月到期，波动率20%）：组合价值 {float(value0):.2f}，Delta = {float(delta):.3f}")
    print(f"   一日99% VaR：Delta-正态近似 {var_delta:.3f}，蒙特卡洛完全重估 {var_mc:.3f}")
    print(f"   损失分布：均值 {loss.mean():.3f}，偏度 {stats.skew(loss):.2f}，损失>0的概率 {np.mean(loss > 0):.2f}")
    long_var = np.quantile(s0 - s1, 1 - p)
    print(f"   对照：持有1份标的的一日99% VaR：蒙特卡洛 {long_var:.3f}，Delta-正态 {s0 * daily * stats.norm.ppf(1 - p):.3f}")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
