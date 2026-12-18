"""
第8章 预测—信号—组合—执行：同一个预测在决策链条各环节的损耗（模拟数据）

横截面N只资产，预测分数z与下一日收益的信息系数为IC，分数本身服从AR(1)（信号会衰减）。
  A. 预测保持不变，逐步加入现实约束：风险调整的比例权重 -> 不做风险调整 -> 五分位多空 ->
     只做多 -> 延迟一日执行 -> 扣除交易成本 -> 部分调仓；
     报告转移系数TC、毛夏普、基本法则的预测值TC*IC*sqrt(252N)、换手率与净夏普；
  B. 部分调仓速度kappa与净夏普；
  C. 整数手约束：不同资金规模下实际持仓对目标权重的偏离。
运行：python ch8_decision_chain_experiment.py   （约1分钟）
"""
from __future__ import annotations

import numpy as np

N, T, IC, PHI = 200, 2520, 0.02, 0.90          # 资产数、交易日、日度IC、分数的自相关系数
COST = 0.0005                                   # 单边交易成本5个基点
DAYS = 252


def simulate(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回分数z[t, i]（t日收盘可得）、下一日收益ret[t, i]（t+1日实现）与各资产特质波动率"""
    rng = np.random.default_rng(seed)
    sigma = np.exp(rng.normal(np.log(0.02), 0.4, N))               # 日特质波动率，中位数2%
    z = np.empty((T, N))
    z[0] = rng.standard_normal(N)
    for t in range(1, T):
        z[t] = PHI * z[t - 1] + np.sqrt(1 - PHI ** 2) * rng.standard_normal(N)
    market = 0.01 * rng.standard_normal((T, 1))
    ret = market + sigma * (IC * z + np.sqrt(1 - IC ** 2) * rng.standard_normal((T, N)))
    return z, ret, sigma


def normalize(w: np.ndarray) -> np.ndarray:
    """按行缩放为总杠杆1（多空各0.5，或只做多时权重和为1）"""
    return w / np.abs(w).sum(axis=1, keepdims=True)


def target_weights(z: np.ndarray, sigma: np.ndarray, rule: str) -> np.ndarray:
    zc = z - z.mean(axis=1, keepdims=True)
    if rule == "risk":                                              # 比例于z/sigma：对角协方差下的最优方向
        w = zc / sigma
        return normalize(w - w.mean(axis=1, keepdims=True))
    if rule == "score":                                             # 比例于z，不做风险调整
        return normalize(zc)
    rank = z.argsort(axis=1).argsort(axis=1)
    top, bottom = rank >= N - N // 5, rank < N // 5
    if rule == "quintile":
        return normalize(top.astype(float) - bottom.astype(float))
    if rule == "long":                                              # 只做多最高的五分位
        return normalize(top.astype(float))
    raise ValueError(rule)


def partial_adjust(target: np.ndarray, kappa: float) -> np.ndarray:
    """每日只向目标权重调整kappa的比例"""
    w = np.empty_like(target)
    w[0] = kappa * target[0]
    for t in range(1, len(target)):
        w[t] = w[t - 1] + kappa * (target[t] - w[t - 1])
    return w


def evaluate(w: np.ndarray, z: np.ndarray, ret: np.ndarray, sigma: np.ndarray, delay: int = 0,
             cost: float = 0.0, active: bool = False) -> tuple[float, float, float, float]:
    """返回(转移系数TC, 年化夏普或信息比率, 日均单边换手率, 年化收益%)；delay为执行延迟的天数"""
    if delay:
        w, z, ret = w[:-delay], z[delay:], ret[delay:]             # t日的收益由t-delay日的目标权重获得
    turnover = np.r_[np.abs(w[0]).sum(), np.abs(np.diff(w, axis=0)).sum(axis=1)]
    pnl = (w * ret).sum(axis=1) - cost * turnover
    wa = w - 1 / N if active else w                                # 只做多时评价相对等权基准的主动部分
    if active:
        pnl = pnl - ret.mean(axis=1)
    risk_w = wa * sigma
    zc = z - z.mean(axis=1, keepdims=True)
    tc = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(risk_w[::5], zc[::5])])
    return float(tc), float(pnl.mean() / pnl.std() * np.sqrt(DAYS)), float(turnover.mean() / 2), \
        float(100 * DAYS * pnl.mean())


def experiment_a(seeds: range = range(10)) -> None:
    stages = [("1 风险调整比例权重", "risk", {}), ("2 分数比例权重", "score", {}), ("3 五分位多空等权", "quintile", {}),
              ("4 只做多最高五分位", "long", {"active": True}),
              ("5 = 3 + 延迟一日", "quintile", {"delay": 1}),
              ("6 = 5 + 成本5bp", "quintile", {"delay": 1, "cost": COST}),
              ("7 = 6 + 部分调仓0.2", "quintile", {"delay": 1, "cost": COST, "kappa": 0.2})]
    out = {name: [] for name, _, _ in stages}
    ics = []
    for seed in seeds:
        z, ret, sigma = simulate(seed)
        ics.append(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(z, (ret - ret.mean(1, keepdims=True)) / sigma)]))
        for name, rule, kw in stages:
            kw = dict(kw)
            w = target_weights(z, sigma, rule)
            if "kappa" in kw:
                w = normalize(partial_adjust(w, kw.pop("kappa"))[20:])
                out[name].append(evaluate(w, z[20:], ret[20:], sigma, **kw))
            else:
                out[name].append(evaluate(w, z, ret, sigma, **kw))
    law = np.mean(ics) * np.sqrt(DAYS * N)
    print(f"A. 实现的日度IC = {np.mean(ics):.4f}；IC*sqrt(252N) = {law:.2f}（{len(seeds)}个种子均值）")
    print(f"   {'环节':20s}{'TC':>6s}{'夏普':>7s}{'TC×法则':>8s}{'日换手%':>8s}{'年化收益%':>9s}")
    for name, v in out.items():
        m = np.mean(v, axis=0)
        print(f"   {name:20s}{m[0]:6.2f}{m[1]:7.2f}{m[0] * law:8.2f}{100 * m[2]:8.1f}{m[3]:9.2f}")


def experiment_b(seeds: range = range(10)) -> None:
    print("\nB. 部分调仓速度kappa（五分位多空，延迟一日，成本5bp）：TC / 净夏普 / 日换手% / 年化净收益%")
    for kappa in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02):
        rows = []
        for seed in seeds:
            z, ret, sigma = simulate(seed)
            w = normalize(partial_adjust(target_weights(z, sigma, "quintile"), kappa)[60:])
            rows.append(evaluate(w, z[60:], ret[60:], sigma, delay=1, cost=COST))
        m = np.mean(rows, axis=0)
        print(f"   kappa={kappa:<5}{m[0]:6.2f}{m[1]:7.2f}{100 * m[2]:8.1f}{m[3]:9.2f}")


def to_shares(weights: np.ndarray, capital: float, price: np.ndarray, lot: int = 100) -> np.ndarray:
    """目标权重 -> 整数手的目标股数（向零取整，避免超出资金）"""
    return np.trunc(capital * weights / price / lot) * lot


def experiment_c(seeds: range = range(10)) -> None:
    print("\nC. 整数手约束（只做多最高五分位40只，每手100股）：资金 / 实际与目标权重的相关系数 / 未投出资金% / 持仓为0的股票数")
    for capital in (2e5, 1e6, 5e6, 5e7):
        rows = []
        for seed in seeds:
            rng = np.random.default_rng(100 + seed)
            z, _, sigma = simulate(seed)
            w = target_weights(z[-1:], sigma, "long")[0]
            w = np.where(w > 0, w * (1 + 0.5 * rng.random(N)), 0)   # 加入权重差异
            w /= w.sum()
            price = np.exp(rng.normal(np.log(25), 0.9, N))
            real = to_shares(w, capital, price) * price / capital
            held = w > 0
            rows.append((np.corrcoef(real[held], w[held])[0, 1] if real[held].std() > 0 else 0.0,
                         100 * (1 - real.sum()), np.sum(held & (real == 0))))
        m = np.mean(rows, axis=0)
        print(f"   {capital:>12,.0f}{m[0]:8.3f}{m[1]:8.1f}{m[2]:8.1f}")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
