"""
第8章 交易成本与容量约束：资金规模、市场冲击与策略容量（模拟数据）

沿用 ch8_decision_chain_experiment.py 的环境（200只资产、日度IC=0.02、五分位多空、延迟一日执行），
为每只资产加入日均成交额ADV，并在比例成本之外加入平方根冲击成本：
    单位冲击成本 = Y * sigma_i * sqrt(交易金额 / ADV_i)
  A. 不同资金规模下的净收益、净夏普、年利润与参与率；与平方根法则的解析容量比较；
  B. 调仓速度、参与率上限对容量的影响；
  C. 压力状态（成交额减半、波动率加倍）下的容量；
  D. 各资金规模下利润最大的调仓速度。
运行：python ch8_capacity_experiment.py   （约1分钟）
"""
from __future__ import annotations

import numpy as np

from ch8_decision_chain_experiment import COST, DAYS, N, normalize, partial_adjust, simulate, target_weights

Y_IMPACT = 1.0                                   # 冲击系数
SIZES = (1e7, 1e8, 3e8, 1e9, 3e9, 1e10, 3e10)


def make_adv(seed: int) -> np.ndarray:
    """各资产的日均成交额（元）：对数正态，中位数5亿元"""
    return np.exp(np.random.default_rng(1000 + seed).normal(np.log(5e8), 1.0, N))


def cap_trades(target: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """逐日调仓，但每只资产每日的权重变动不超过limit（参与率上限折算成的权重）"""
    w = np.empty_like(target)
    w[0] = np.clip(target[0], -limit, limit)
    for t in range(1, len(target)):
        w[t] = w[t - 1] + np.clip(target[t] - w[t - 1], -limit, limit)
    return w


def run(z: np.ndarray, ret: np.ndarray, sigma: np.ndarray, adv: np.ndarray, capital: float, kappa: float = 1.0,
        max_part: float | None = None, vol_mult: float = 1.0) -> dict[str, float]:
    """给定资金规模的净表现；仓位在t日收盘确定、延迟一日后持有"""
    target = target_weights(z, sigma, "quintile")
    w = partial_adjust(target, kappa) if kappa < 1 else target
    if max_part is not None:
        w = cap_trades(w, max_part * adv / capital)
    else:
        w = normalize(w[60:])
        z, ret = z[60:], ret[60:]
    if max_part is not None:
        w, ret = w[60:], ret[60:]
    w, ret = w[:-1], ret[1:]                                        # 延迟一日
    dw = np.abs(np.diff(w, axis=0, prepend=w[:1]))
    part = capital * dw / adv                                       # 各资产当日交易额占成交额的比例
    linear = COST * dw.sum(axis=1)
    impact = (dw * Y_IMPACT * vol_mult * sigma * np.sqrt(part)).sum(axis=1)
    gross = (w * ret).sum(axis=1)
    net = gross - linear - impact
    traded = dw.sum(axis=1)
    return {"gross": DAYS * gross.mean(), "linear": DAYS * linear.mean(), "impact": DAYS * impact.mean(),
            "net": DAYS * net.mean(), "sharpe": net.mean() / net.std() * np.sqrt(DAYS),
            "profit": capital * DAYS * net.mean(), "part": float((part * dw).sum() / traded.sum()),
            "lev": float(np.abs(w).sum(axis=1).mean())}


def average(seeds: range, **kw) -> dict[str, float]:
    rows = []
    adv_mult = kw.pop("adv_mult", 1.0)
    for seed in seeds:
        z, ret, sigma = simulate(seed)
        rows.append(run(z, ret, sigma, make_adv(seed) * adv_mult, **kw))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def capacity(seeds: range, **kw) -> tuple[float, float, float, float]:
    """由小规模下的冲击成本拟合 impact = k*sqrt(A)，返回(alpha, k, 盈亏平衡规模, 利润最大规模)"""
    base = average(seeds, capital=1e8, **dict(kw))
    alpha, k = base["gross"] - base["linear"], base["impact"] / np.sqrt(1e8)
    return alpha, k, (alpha / k) ** 2, (2 * alpha / (3 * k)) ** 2


def experiment_a(seeds: range) -> None:
    for kappa in (1.0, 0.2, 0.05):
        alpha, k, a_max, a_star = capacity(seeds, kappa=kappa)
        print(f"\nA. 调仓速度kappa={kappa}：扣除比例成本后的年化收益alpha={100 * alpha:.2f}%；"
              f"解析的盈亏平衡规模 {a_max / 1e8:.1f}亿元，利润最大规模 {a_star / 1e8:.1f}亿元")
        print(f"   {'规模(亿元)':>10s}{'毛收益%':>8s}{'比例成本%':>9s}{'冲击成本%':>9s}{'净收益%':>8s}{'净夏普':>7s}"
              f"{'年利润(亿元)':>11s}{'加权参与率%':>10s}")
        for a in SIZES:
            m = average(seeds, capital=a, kappa=kappa)
            print(f"   {a / 1e8:10.1f}{100 * m['gross']:8.2f}{100 * m['linear']:9.2f}{100 * m['impact']:9.2f}"
                  f"{100 * m['net']:8.2f}{m['sharpe']:7.2f}{m['profit'] / 1e8:11.2f}{100 * m['part']:10.2f}")


def experiment_b(seeds: range) -> None:
    print("\nB. 参与率上限（kappa=0.2；每只资产每日交易额不超过其成交额的2%）：规模 / 净收益% / 净夏普 / 年利润 / 平均杠杆")
    for a in (1e9, 3e9, 1e10, 3e10):
        m = average(seeds, capital=a, kappa=0.2, max_part=0.02)
        m0 = average(seeds, capital=a, kappa=0.2)
        print(f"   {a / 1e8:8.0f}亿  有上限: {100 * m['net']:6.2f} {m['sharpe']:5.2f} {m['profit'] / 1e8:6.2f} "
              f"杠杆{m['lev']:.2f} | 无上限: {100 * m0['net']:6.2f} {m0['sharpe']:5.2f} {m0['profit'] / 1e8:6.2f}")


def experiment_d(seeds: range) -> None:
    print("\nD. 各资金规模下年利润最大的调仓速度：规模 / kappa / 净收益% / 年利润(亿元)")
    for a in (1e8, 1e9, 3e9, 1e10, 3e10, 1e11):
        best = max(((kp, average(seeds, capital=a, kappa=kp)) for kp in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)),
                   key=lambda item: item[1]["profit"])
        print(f"   {a / 1e8:8.0f}亿  kappa={best[0]:<5} {100 * best[1]['net']:6.2f} {best[1]['profit'] / 1e8:7.2f}")


def experiment_c(seeds: range) -> None:
    print("\nC. 压力状态（成交额减半、波动率加倍，kappa=0.2）")
    for name, kw in (("正常", {}), ("压力", {"adv_mult": 0.5, "vol_mult": 2.0})):
        alpha, k, a_max, a_star = capacity(seeds, kappa=0.2, **kw)
        m = average(seeds, capital=1e9, kappa=0.2, **dict(kw))
        print(f"   {name}: 盈亏平衡规模 {a_max / 1e8:6.1f}亿元，利润最大规模 {a_star / 1e8:6.1f}亿元；"
              f"10亿元规模下冲击成本 {100 * m['impact']:.2f}%，净收益 {100 * m['net']:.2f}%")


if __name__ == "__main__":
    s = range(10)
    experiment_a(s)
    experiment_b(s)
    experiment_c(s)
    experiment_d(s)
