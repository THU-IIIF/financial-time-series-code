"""
第8章 从协整关系到交易信号：价差、标准化与阈值规则（模拟数据）

三种数据生成过程（日频10年，对数价格）：
  cointegrated：p1 = alpha + beta p2 + u，u为AR(1)（系数0.95，半衰期约13.5日）；
  independent ：p1、p2为相互独立的随机游走（不存在协整关系）；
  break       ：前6年协整，此后价差变为随机游走（关系破裂）。
两种参数估计方式：
  全样本（前视）：beta与价差的均值、标准差由全部10年数据估计；
  滚动（样本外）：每天只用过去252日数据回归，取当日残差除以窗口内残差标准差。
交易规则：|z|>2开仓、|z|<0.5平仓、可选|z|>4止损；信号次日执行，每条腿单边成本5个基点。
运行：python ch8_spread_signal_experiment.py   （约10秒）
"""
from __future__ import annotations

import numpy as np

DAYS, YEARS = 252, 10
BETA, PHI = 1.2, 0.95
WINDOW, Z_OPEN, Z_CLOSE, COST = 252, 2.0, 0.5, 5e-4


def simulate(kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = YEARS * DAYS
    p2 = np.cumsum(0.015 * rng.standard_normal(n))
    if kind == "independent":
        return np.cumsum(0.018 * rng.standard_normal(n)), p2
    e = 0.005 * rng.standard_normal(n)
    u = np.zeros(n)
    for t in range(1, n):
        phi = 1.0 if (kind == "break" and t >= 6 * DAYS) else PHI
        u[t] = phi * u[t - 1] + e[t]
    return 0.5 + BETA * p2 + u, p2


def rolling_zscore(p1: np.ndarray, p2: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """每个t只用(t-window, t]的数据回归p1对p2，返回斜率与当日标准化残差"""
    c = [np.r_[0.0, np.cumsum(v)] for v in (p2, p1, p2 * p2, p2 * p1, p1 * p1)]
    t = np.arange(window, len(p1) + 1)
    sx, sy, sxx, sxy, syy = (ci[t] - ci[t - window] for ci in c)
    b = (sxy - sx * sy / window) / (sxx - sx ** 2 / window)
    a = (sy - b * sx) / window
    sse = syy - a * sy - b * sxy
    beta, z = np.full(len(p1), np.nan), np.full(len(p1), np.nan)
    beta[window - 1:] = b
    z[window - 1:] = (p1[window - 1:] - a - b * p2[window - 1:]) / np.sqrt(sse / (window - 2))
    return beta, z


def full_sample_zscore(p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, a = np.polyfit(p2, p1, 1)
    u = p1 - a - b * p2
    return np.full(len(p1), b), u / u.std(ddof=2)


def positions(z: np.ndarray, z_stop: float | None = None) -> np.ndarray:
    """阈值规则的状态机：+1做多价差，-1做空价差，0空仓；止损后须等z回到平仓区间才可再开仓"""
    w = np.zeros(len(z))
    state, locked = 0.0, False
    for t, zt in enumerate(z):
        if np.isnan(zt):
            continue
        if locked and abs(zt) < Z_CLOSE:
            locked = False
        if state != 0 and abs(zt) < Z_CLOSE:
            state = 0.0
        elif state != 0 and z_stop is not None and abs(zt) > z_stop:
            state, locked = 0.0, True
        elif state == 0 and not locked and abs(zt) > Z_OPEN and (z_stop is None or abs(zt) < z_stop):
            state = -np.sign(zt)
        w[t] = state
    return w


def backtest(p1: np.ndarray, p2: np.ndarray, beta: np.ndarray, w: np.ndarray, start: int,
             end: int | None = None) -> dict[str, float]:
    """t日收盘形成的仓位w_t在t+1日获得收益；收益按总敞口1+|beta|归一化"""
    r1, r2 = np.diff(p1), np.diff(p2)
    b = np.nan_to_num(beta[:-1], nan=0.0)
    gross = 1 + np.abs(b)
    pnl = w[:-1] * (r1 - b * r2) / gross
    pnl = pnl - COST * np.abs(np.diff(np.r_[0.0, w[:-1]]))
    pnl, pos = pnl[start:end], w[start:-1][:len(pnl[start:end])]
    wealth = np.cumsum(pnl)
    trades = np.sum((np.diff(np.r_[0.0, pos]) != 0) & (pos != 0))
    sd = pnl.std(ddof=1)
    return {"sharpe": pnl.mean() / sd * np.sqrt(DAYS) if sd > 0 else 0.0, "ret": pnl.mean() * DAYS,
            "mdd": float(np.max(np.maximum.accumulate(wealth) - wealth)),
            "trades": trades / (len(pnl) / DAYS), "in_market": float(np.mean(pos != 0))}


def main(n_seeds: int = 200) -> None:
    kinds = {"cointegrated": "协整", "independent": "独立随机游走", "break": "第7年起关系破裂"}
    schemes = ("全样本(前视)", "滚动", "滚动+止损")
    print(f"{'':16s}{'方式':14s}{'夏普':>7s}{'年化收益%':>9s}{'最大回撤%':>9s}{'年交易次数':>9s}{'持仓比例':>8s}")
    for kind, label in kinds.items():
        res = {s: [] for s in schemes}
        for seed in range(n_seeds):
            p1, p2 = simulate(kind, seed)
            b_full, z_full = full_sample_zscore(p1, p2)
            b_roll, z_roll = rolling_zscore(p1, p2, WINDOW)
            res["全样本(前视)"].append(backtest(p1, p2, b_full, positions(z_full), WINDOW))
            res["滚动"].append(backtest(p1, p2, b_roll, positions(z_roll), WINDOW))
            res["滚动+止损"].append(backtest(p1, p2, b_roll, positions(z_roll, 4.0), WINDOW))
        for s in schemes:
            m = {k: np.mean([r[k] for r in res[s]]) for k in res[s][0]}
            print(f"{label:14s}{s:14s}{m['sharpe']:7.2f}{100 * m['ret']:9.2f}{100 * m['mdd']:9.2f}"
                  f"{m['trades']:9.1f}{m['in_market']:8.2f}")
    pre, post = [], []
    for seed in range(n_seeds):
        p1, p2 = simulate("break", seed)
        b_roll, z_roll = rolling_zscore(p1, p2, WINDOW)
        w = positions(z_roll)
        pre.append(backtest(p1, p2, b_roll, w, WINDOW, 6 * DAYS))
        post.append(backtest(p1, p2, b_roll, w, 6 * DAYS))
    for name, v in (("破裂前(第2-6年)", pre), ("破裂后(第7-10年)", post)):
        print(f"关系破裂情形、滚动估计，{name}: 夏普 {np.mean([r['sharpe'] for r in v]):.2f}，"
              f"年化收益 {100 * np.mean([r['ret'] for r in v]):.2f}%，最大回撤 {100 * np.mean([r['mdd'] for r in v]):.2f}%")
    # 图示数据：协整情形种子0的滚动z值与仓位（第3、4年）
    p1, p2 = simulate("cointegrated", 0)
    beta, z = rolling_zscore(p1, p2, WINDOW)
    w = positions(z)
    seg = slice(2 * DAYS, 4 * DAYS)
    with open("ch8_spread_z_coords.txt", "w") as fh:
        fh.write(" ".join(f"({i},{v:.2f})" for i, v in enumerate(z[seg])) + "\n")
        fh.write(" ".join(f"({i},{v:.0f})" for i, v in enumerate(w[seg])) + "\n")
    print(f"图示区间内滚动beta范围: {np.nanmin(beta[seg]):.2f} - {np.nanmax(beta[seg]):.2f}（真实值{BETA}）")
    bs = [rolling_zscore(*simulate("cointegrated", s), WINDOW)[0] for s in range(50)]
    print(f"滚动beta的时间序列标准差（50个种子平均）: {np.mean([np.nanstd(b) for b in bs]):.3f}")


if __name__ == "__main__":
    main()
