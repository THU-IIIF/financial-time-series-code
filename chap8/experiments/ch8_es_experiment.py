"""
第8章 Expected Shortfall：尾部形状、估计误差、次可加性与动态预测（模拟数据）

依赖同目录下的 ch8_var_experiment.py（GARCH(1,1)-t数据生成、EWMA与GARCH估计）。
  A. 方差为1的正态分布与t分布的VaR、ES及其比值；
  B. 经验VaR与经验ES的抽样误差随窗口长度的变化；
  C. VaR不满足次可加性的数值例子；
  D. 一日ES的样本外预测：历史模拟、EWMA正态、GARCH-t与过滤历史模拟，与真实ES比较。
运行：python ch8_es_experiment.py   （约2分钟）
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from ch8_var_experiment import DAYS, NU, START, ewma_vol, fit_garch, garch_filter, simulate, t_quantile


def es_normal(p: float) -> float:
    """标准正态损失的ES(p)"""
    return float(stats.norm.pdf(stats.norm.ppf(p)) / p)


def es_t(p: float, nu: float) -> float:
    """方差标准化为1的t分布损失的ES(p)"""
    q = stats.t.ppf(p, nu)
    return float(stats.t.pdf(q, nu) / p * (nu + q ** 2) / (nu - 1) * np.sqrt((nu - 2) / nu))


def tail_stats(loss: np.ndarray, p: float) -> tuple[float, float]:
    """经验VaR与经验ES：ES为不小于VaR的损失的平均"""
    var = np.quantile(loss, 1 - p)
    return float(var), float(loss[loss >= var].mean())


def experiment_a() -> None:
    print("A. 方差为1的分布：VaR / ES / ES与VaR之比")
    for p in (0.05, 0.025, 0.01):
        row = f"   p={p:<6.3f}"
        for name, var, es in (("正态", -stats.norm.ppf(p), es_normal(p)),
                              ("t(5)", -t_quantile(p, 5), es_t(p, 5)), ("t(3)", -t_quantile(p, 3), es_t(p, 3))):
            row += f"  {name}: {var:.3f} / {es:.3f} / {es / var:.3f}"
        print(row)


def experiment_b(reps: int = 20000) -> None:
    rng = np.random.default_rng(0)
    print("\nB. 经验估计的相对标准差（t(5)新息，估计值标准差/真实值）")
    for p in (0.025, 0.01):
        true_var, true_es = -t_quantile(p, NU), es_t(p, NU)
        for w in (250, 1000, 2500):
            x = -rng.standard_t(NU, (reps, w)) * np.sqrt((NU - 2) / NU)
            var = np.quantile(x, 1 - p, axis=1)
            es = np.array([row[row >= v].mean() for row, v in zip(x, var)])
            print(f"   p={p:<6.3f} W={w:5d}  尾部样本数≈{w * p:5.1f}  VaR {var.std() / true_var:.3f}"
                  f"  ES {es.std() / true_es:.3f}  ES偏差 {es.mean() / true_es - 1:+.3f}")


def experiment_c(n: int = 2_000_000) -> None:
    rng = np.random.default_rng(1)
    p = 0.05
    a = 100.0 * (rng.random(n) < 0.04)                      # 两笔独立贷款，各以4%的概率损失100
    b = 100.0 * (rng.random(n) < 0.04)
    va, _ = tail_stats(a, p)
    vs, _ = tail_stats(a + b, p)
    es_a = 100 * 0.04 / p                                    # 解析值：最差5%情形中的平均损失
    prob_any = 1 - 0.96 ** 2
    es_sum = (100 * (prob_any - 0.04 ** 2) + 200 * 0.04 ** 2) / p if prob_any <= p else \
        (100 * (p - 0.04 ** 2) + 200 * 0.04 ** 2) / p
    print("\nC. 两笔独立贷款（各以4%概率损失100），p=5%")
    print(f"   单笔: VaR = {va:.0f}, ES = {es_a:.1f}；合并: VaR = {vs:.0f}, ES = {es_sum:.1f}；"
          f"至少一笔违约的概率 {prob_any:.4f}")
    print(f"   VaR: {vs:.0f} > {va:.0f} + {va:.0f}（不满足次可加性）；ES: {es_sum:.1f} <= {2 * es_a:.1f}")


def experiment_d(p: float = 0.025, seeds: range = range(20)) -> None:
    names = ("HS-250", "HS-1000", "EWMA-正态", "GARCH-t", "过滤HS", "真实值")
    rows = {k: [] for k in names}
    for seed in seeds:
        r, sig = simulate(seed)
        n, loss = len(r), -r
        fc = {k: (np.full(n, np.nan), np.full(n, np.nan)) for k in names}
        sig_e = ewma_vol(r)
        z_loss = loss / sig_e
        g, s2 = None, None
        for t in range(START, n):
            fc["HS-250"][0][t], fc["HS-250"][1][t] = tail_stats(loss[t - 250:t], p)
            fc["HS-1000"][0][t], fc["HS-1000"][1][t] = tail_stats(loss[t - 1000:t], p)
            fc["EWMA-正态"][0][t], fc["EWMA-正态"][1][t] = -sig_e[t] * stats.norm.ppf(p), sig_e[t] * es_normal(p)
            zv, ze = tail_stats(z_loss[t - 1000:t], p)
            fc["过滤HS"][0][t], fc["过滤HS"][1][t] = sig_e[t] * zv, sig_e[t] * ze
            if (t - START) % DAYS == 0:
                g = fit_garch(r[t - 1000:t], "t")
                s2 = garch_filter(g, r[t - 1000:t])[-1]
            else:
                s2 = g[0] + g[1] * r[t - 1] ** 2 + g[2] * s2
            fc["GARCH-t"][0][t], fc["GARCH-t"][1][t] = -np.sqrt(s2) * t_quantile(p, g[3]), np.sqrt(s2) * es_t(p, g[3])
        fc["真实值"] = (-sig * t_quantile(p, NU), sig * es_t(p, NU))
        true_es = fc["真实值"][1][START:]
        y = loss[START:]
        for k in names:
            var, es = fc[k][0][START:], fc[k][1][START:]
            hit = y > var
            rows[k].append((hit.mean(), es.mean(), np.sqrt(np.mean((es - true_es) ** 2)),
                            y[hit].mean() / es[hit].mean()))
    print(f"\nD. 一日ES预测（p={p}，{len(seeds)}个种子）：VaR突破率% / 平均ES% / 相对真实ES的RMSE% / 突破日实际损失与预测ES之比")
    for k in names:
        m = np.mean(rows[k], axis=0)
        print(f"   {k:10s}{100 * m[0]:7.2f}{100 * m[1]:8.3f}{100 * m[2]:8.3f}{m[3]:8.3f}")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
    experiment_d()
