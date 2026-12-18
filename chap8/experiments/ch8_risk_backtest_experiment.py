"""
第8章 VaR/ES回测：覆盖率与独立性检验、ES检验、联合评分与分状态回测（模拟数据）

依赖同目录下的 ch8_var_experiment.py 与 ch8_es_experiment.py（GARCH(1,1)-t数据与各类预测方法）。
  A. 无条件覆盖检验的精确功效（二项分布直接计算）与250日"红黄绿灯"区间的概率；
  B. 各VaR方法（p=1%）在252日与2520日回测窗口上被UC、IND、CC检验拒绝的比例；
  C. ES回测（p=2.5%）：超额残差检验、Z统计量、FZ0联合评分及其Diebold-Mariano比较；
  D. 按事前波动率状态分组的VaR突破率（p=1%）；并输出一条样本路径的突破日期。
运行：python ch8_risk_backtest_experiment.py   （100个种子，双进程约3分钟）
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats
from scipy.special import xlogy

from ch8_es_experiment import es_normal, es_t, tail_stats
from ch8_var_experiment import DAYS, NU, START, ewma_vol, fit_garch, garch_filter, simulate, t_quantile

METHODS = ("HS-250", "HS-1000", "EWMA-正态", "GARCH-t", "过滤HS", "真实值")
P_VAR, P_ES = 0.01, 0.025
CRIT1, CRIT2 = stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2)


# ---------------------------------------------------------------- 检验统计量
def lr_uc(hit: np.ndarray, p: float) -> float:
    """Kupiec无条件覆盖检验的似然比统计量，原假设下渐近服从chi2(1)"""
    t, n1 = len(hit), int(hit.sum())
    pi = n1 / t
    loglik0 = xlogy(n1, p) + xlogy(t - n1, 1 - p)
    loglik1 = xlogy(n1, pi) + xlogy(t - n1, 1 - pi)        # xlogy(0, 0) = 0
    return float(-2 * (loglik0 - loglik1))


def lr_ind(hit: np.ndarray) -> float:
    """Christoffersen独立性检验（一阶马尔可夫备择），原假设下渐近服从chi2(1)"""
    prev, curr = hit[:-1].astype(bool), hit[1:].astype(bool)
    n00, n01 = int(np.sum(~prev & ~curr)), int(np.sum(~prev & curr))
    n10, n11 = int(np.sum(prev & ~curr)), int(np.sum(prev & curr))
    if n01 + n11 == 0 or n10 + n11 == 0:                    # 没有突破（或无从估计pi_11）时不拒绝
        return 0.0
    pi01, pi11 = n01 / (n00 + n01), n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    loglik0 = xlogy(n01 + n11, pi) + xlogy(n00 + n10, 1 - pi)
    loglik1 = xlogy(n01, pi01) + xlogy(n00, 1 - pi01) + xlogy(n11, pi11) + xlogy(n10, 1 - pi11)
    return float(-2 * (loglik0 - loglik1))


def es_residual_test(loss: np.ndarray, var: np.ndarray, es: np.ndarray) -> float:
    """超额残差检验：突破日的(L-ES)/ES均值是否为0；返回单侧p值（备择：ES被低估）"""
    hit = loss > var
    if hit.sum() < 3:
        return 1.0
    x = (loss[hit] - es[hit]) / es[hit]
    tstat = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    return float(stats.t.sf(tstat, len(x) - 1))


def z_es(loss: np.ndarray, var: np.ndarray, es: np.ndarray, p: float) -> float:
    """Acerbi-Szekely第二统计量（按损失的符号约定）：正值表示风险被低估"""
    return float(np.sum(loss * (loss > var) / es) / (len(loss) * p) - 1)


def fz0(loss: np.ndarray, var: np.ndarray, es: np.ndarray, p: float) -> np.ndarray:
    """FZ0联合评分（损失的符号约定，要求es>0），越小越好"""
    return (loss > var) * (loss - var) / (p * es) + var / es + np.log(es) - 1


def dm_stat(d: np.ndarray) -> float:
    """评分差序列d的Diebold-Mariano统计量，Newey-West长期方差，滞后阶数T^(1/3)"""
    t, d0 = len(d), d - d.mean()
    lrv = d0 @ d0 / t
    lags = int(t ** (1 / 3))
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (d0[k:] @ d0[:-k]) / t
    return float(d.mean() / np.sqrt(lrv / t))


# ---------------------------------------------------------------- 预测
def forecasts(seed: int) -> dict:
    """返回样本外各方法的VaR(1%)、VaR(2.5%)、ES(2.5%)，以及损失与事前波动率状态"""
    r, sig = simulate(seed)
    n, loss = len(r), -r
    sig_e = ewma_vol(r)
    z = loss / sig_e
    out = {k: np.full((3, n), np.nan) for k in METHODS}
    regime = np.zeros(n, dtype=int)
    g = s2 = None
    for t in range(START, n):
        if (t - START) % DAYS == 0:                         # 每年用此前1000日重估GARCH-t
            g = fit_garch(r[t - 1000:t], "t")
            s2 = garch_filter(g, r[t - 1000:t])[-1]
        else:
            s2 = g[0] + g[1] * r[t - 1] ** 2 + g[2] * s2
        sg = np.sqrt(s2)
        zw = z[t - 1000:t]
        for name, w in (("HS-250", 250), ("HS-1000", 1000)):
            lw = loss[t - w:t]
            out[name][:, t] = (np.quantile(lw, 1 - P_VAR), *tail_stats(lw, P_ES))
        out["EWMA-正态"][:, t] = sig_e[t] * np.array([-stats.norm.ppf(P_VAR), -stats.norm.ppf(P_ES), es_normal(P_ES)])
        out["GARCH-t"][:, t] = sg * np.array([-t_quantile(P_VAR, g[3]), -t_quantile(P_ES, g[3]), es_t(P_ES, g[3])])
        out["过滤HS"][:, t] = sig_e[t] * np.array([np.quantile(zw, 1 - P_VAR), *tail_stats(zw, P_ES)])
        # 波动率状态：sig_e[t]只用到t-1日为止的数据，与此前1000日的EWMA波动率比较
        rank = np.mean(sig_e[t - 1000:t] < sig_e[t])
        regime[t] = 0 if rank < 1 / 3 else (1 if rank < 2 / 3 else 2)
    out["真实值"] = sig * np.array([[-t_quantile(P_VAR, NU)], [-t_quantile(P_ES, NU)], [es_t(P_ES, NU)]])
    return {"loss": loss[START:], "regime": regime[START:], **{k: v[:, START:] for k, v in out.items()}}


def evaluate(seed: int) -> dict:
    fc = forecasts(seed)
    loss, res = fc["loss"], {}
    score = {k: fz0(loss, fc[k][1], fc[k][2], P_ES) for k in METHODS}
    for k in METHODS:
        v1, v25, es = fc[k]
        hit = loss > v1
        long_ = (lr_uc(hit, P_VAR), lr_ind(hit))
        short = [(lr_uc(h, P_VAR), lr_ind(h), int(h.sum())) for h in hit.reshape(-1, DAYS)]
        es_short = [es_residual_test(loss[i:i + DAYS], v25[i:i + DAYS], es[i:i + DAYS])
                    for i in range(0, len(loss), DAYS)]
        res[k] = {
            "rate": hit.mean(), "long": long_, "short": short,
            "es_p": es_residual_test(loss, v25, es), "es_p_short": es_short,
            "ratio": loss[loss > v25].mean() / es[loss > v25].mean(),
            "z": z_es(loss, v25, es, P_ES), "fz": score[k].mean(),
            "dm_hs": dm_stat(score[k] - score["HS-250"]) if k != "HS-250" else np.nan,
            "dm_true": dm_stat(score[k] - score["真实值"]) if k != "真实值" else np.nan,
            "regime": [(int(hit[fc["regime"] == j].sum()), int((fc["regime"] == j).sum())) for j in range(3)],
            "hit_days": np.flatnonzero(hit) if seed == 0 else None,
        }
    return res


# ---------------------------------------------------------------- 各项实验
def experiment_a() -> None:
    print("A1. Kupiec检验（5%水平）的精确拒绝概率：行=回测天数T，列=真实突破概率")
    probs = (0.005, 0.01, 0.015, 0.02, 0.03)
    print("    T     " + "".join(f"{q:>8.1%}" for q in probs) + "   p=1%时的接受域(突破次数)")
    for t in (250, 500, 1000, 2500):
        n = np.arange(t + 1)
        reject = np.array([lr_uc(np.r_[np.ones(k), np.zeros(t - k)], P_VAR) > CRIT1 for k in n])
        accept = n[~reject]
        row = "".join(f"{stats.binom.pmf(n, t, q)[reject].sum():8.3f}" for q in probs)
        print(f"    {t:<6d}{row}   [{accept.min()}, {accept.max()}]")
    print("A2. 250日回测的突破次数落入各区间的概率：绿(0-4) / 黄(5-9) / 红(>=10)")
    for q in (0.01, 0.02, 0.03, 0.04):
        c = stats.binom.cdf([4, 9], 250, q)
        print(f"    真实突破概率{q:.0%}:  {c[0]:.3f} / {c[1] - c[0]:.3f} / {1 - c[1]:.3f}")


def main(seeds: range = range(100)) -> None:
    experiment_a()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(evaluate, seeds))
    ns = len(seeds)

    print(f"\nB. VaR回测（p=1%，{ns}个种子）：5%水平下的拒绝比例")
    print(f"   {'方法':10s}{'突破率%':>8s} | 2520日: {'UC':>6s}{'IND':>6s}{'CC':>6s} | 252日: {'UC':>6s}{'IND':>6s}{'CC':>6s}{'黄灯':>6s}{'红灯':>6s}")
    for k in METHODS:
        long_ = np.array([r[k]["long"] for r in results])
        short = np.array([s for r in results for s in r[k]["short"]])
        rate = np.mean([r[k]["rate"] for r in results])
        cols_l = (np.mean(long_[:, 0] > CRIT1), np.mean(long_[:, 1] > CRIT1), np.mean(long_.sum(1) > CRIT2))
        cols_s = (np.mean(short[:, 0] > CRIT1), np.mean(short[:, 1] > CRIT1), np.mean(short[:, :2].sum(1) > CRIT2),
                  np.mean((short[:, 2] >= 5) & (short[:, 2] <= 9)), np.mean(short[:, 2] >= 10))
        print(f"   {k:10s}{100 * rate:8.2f} |        " + "".join(f"{c:6.2f}" for c in cols_l)
              + " |       " + "".join(f"{c:6.3f}" for c in cols_s))

    print(f"\nC. ES回测（p=2.5%，{ns}个种子）")
    print(f"   {'方法':10s}{'损失/ES':>8s}{'Z均值':>8s}{'残差检验拒绝率 2520日':>20s}{'252日':>8s}"
          f"{'FZ0均值':>10s}{'显著优于HS-250':>14s}{'显著劣于真实值':>14s}")
    for k in METHODS:
        get = lambda key: np.array([r[k][key] for r in results])           # noqa: E731
        ps = np.array([q for r in results for q in r[k]["es_p_short"]])
        print(f"   {k:10s}{get('ratio').mean():8.3f}{get('z').mean():8.3f}{np.mean(get('es_p') < 0.05):20.2f}"
              f"{np.mean(ps < 0.05):8.3f}{get('fz').mean():10.4f}{np.mean(get('dm_hs') < -1.96):14.2f}"
              f"{np.mean(get('dm_true') > 1.96):14.2f}")

    print("\nD. 按事前波动率状态分组的VaR(1%)突破率%（全部种子合并）：低 / 中 / 高波动；各状态天数占比")
    for k in METHODS:
        reg = np.array([r[k]["regime"] for r in results]).sum(axis=0)
        share = reg[:, 1] / reg[:, 1].sum()
        print(f"   {k:10s}" + "".join(f"{100 * h / m:8.2f}" for h, m in reg)
              + "   占比 " + " / ".join(f"{s:.2f}" for s in share))

    print("\n种子0的突破日（样本外第几日，p=1%）：")
    for k in ("HS-250", "GARCH-t"):
        days = results[0][k]["hit_days"]
        print(f"   {k}（{len(days)}次）: " + " ".join(str(d) for d in days))


if __name__ == "__main__":
    main()
