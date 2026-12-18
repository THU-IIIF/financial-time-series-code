"""
第8章 回测中的常见陷阱：两个模拟实验

A. 多重检验：N个完全没有预测能力的策略中，样本内夏普比率最高者的表现及其样本外表现，
   并与"N个独立标准正态最大值"的近似公式比较；
B. 特征选择泄露：从500个纯噪声特征中按全样本相关系数选出10个，再做"样本外"检验，
   与只用训练期数据选择特征的做法比较。
运行：python ch8_pitfalls_experiment.py   （约1分钟）
"""
from __future__ import annotations

import numpy as np
from scipy import stats

DAYS = 252
EULER = 0.5772156649


def sharpe(r: np.ndarray) -> np.ndarray:
    """按列计算年化夏普比率"""
    return r.mean(axis=0) / r.std(axis=0, ddof=1) * np.sqrt(DAYS)


def expected_max_sharpe(n: int, years: float) -> float:
    """真实夏普为0时，N次独立试验中最大样本夏普比率的近似期望"""
    if n == 1:
        return 0.0
    z = (1 - EULER) * stats.norm.ppf(1 - 1 / n) + EULER * stats.norm.ppf(1 - 1 / (n * np.e))
    return float(z / np.sqrt(years))


def experiment_a(reps: int = 200, years: int = 5) -> None:
    rng = np.random.default_rng(0)
    t = years * DAYS
    print(f"A. 无预测能力的策略：样本内{years}年、样本外{years}年，重复{reps}次")
    print(f"{'N':>6s}{'最优样本内夏普':>14s}{'公式':>8s}{'其样本外夏普':>14s}{'样本内>1的比例':>16s}")
    for n in (1, 10, 100, 1000):
        best_is, best_oos = [], []
        for _ in range(reps):
            r = 0.01 * rng.standard_normal((2 * t, n), dtype=np.float32)
            s_is = sharpe(r[:t])
            k = int(np.argmax(s_is))
            best_is.append(s_is[k])
            best_oos.append(sharpe(r[t:, [k]])[0])
        print(f"{n:6d}{np.mean(best_is):14.2f}{expected_max_sharpe(n, years):8.2f}"
              f"{np.mean(best_oos):14.2f}{np.mean(np.array(best_is) > 1):16.2f}")


def experiment_b(reps: int = 100, n_obs: int = 1500, n_train: int = 1000,
                 n_feat: int = 500, n_keep: int = 10) -> None:
    rng = np.random.default_rng(1)
    out = {"全样本选特征": [], "仅训练期选特征": []}
    n_sig = []
    for _ in range(reps):
        x = rng.standard_normal((n_obs, n_feat))
        y = rng.standard_normal(n_obs)                              # 与所有特征独立
        corr_full = (x - x.mean(0)).T @ (y - y.mean()) / (n_obs * x.std(0) * y.std())
        n_sig.append(np.sum(np.abs(corr_full) * np.sqrt(n_obs) > 1.96))
        xt, yt = x[:n_train], y[:n_train]
        corr_train = (xt - xt.mean(0)).T @ (yt - yt.mean()) / (n_train * xt.std(0) * yt.std())
        for name, corr in (("全样本选特征", corr_full), ("仅训练期选特征", corr_train)):
            keep = np.argsort(-np.abs(corr))[:n_keep]
            design = np.column_stack([np.ones(n_train), xt[:, keep]])
            coef = np.linalg.lstsq(design, yt, rcond=None)[0]
            pred = np.column_stack([np.ones(n_obs - n_train), x[n_train:, keep]]) @ coef
            y_test = y[n_train:]
            out[name].append(1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - yt.mean()) ** 2))
    print(f"\nB. {n_feat}个纯噪声特征选{n_keep}个，训练{n_train}期、测试{n_obs - n_train}期，重复{reps}次")
    print(f"   全样本中|t|>1.96的特征数：平均 {np.mean(n_sig):.1f}")
    for name, v in out.items():
        print(f"   {name:10s} 测试期R2 均值 {100 * np.mean(v):6.2f}%  标准差 {100 * np.std(v, ddof=1):.2f}%"
              f"  为正的比例 {np.mean(np.array(v) > 0):.2f}")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
