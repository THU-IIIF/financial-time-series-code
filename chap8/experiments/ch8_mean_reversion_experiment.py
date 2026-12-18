"""
第8章 VECM与均值回归：回复速度的含义、估计误差与对交易的影响（模拟数据）

A. VECM与价差AR(1)的对应：二元VECM的调整系数(alpha1, alpha2)与协整系数beta
   决定价差的回复系数 phi = 1 + alpha1 - beta*alpha2；
B. 半衰期的估计误差：不同窗口长度下由AR(1)系数估计的半衰期，以及随机游走被
   误判为"均值回复"的频率；
C. 回复速度、开仓阈值与成本：三种半衰期下，阈值规则的年化净收益。
运行：python ch8_mean_reversion_experiment.py   （约1分钟）
"""
from __future__ import annotations

import numpy as np

DAYS = 252
COST = 5e-4            # 每次仓位变动1个单位的成本（两条腿、按总敞口归一化）


def half_life(phi: np.ndarray | float) -> np.ndarray | float:
    return np.log(2) / -np.log(phi)


def ar1_coef(u: np.ndarray) -> np.ndarray:
    """按行估计含截距的AR(1)系数"""
    x, y = u[:, :-1], u[:, 1:]
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    return ((x - xm) * (y - ym)).sum(1) / ((x - xm) ** 2).sum(1)


# ------------------------------------------------------------------ A. VECM与价差
def experiment_a(n_seeds: int = 200, n: int = 10 * DAYS) -> None:
    a1, a2, beta = -0.04, 0.01, 1.2
    phi_true = 1 + a1 - beta * a2
    est = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        e = 0.01 * rng.standard_normal((n, 2))
        p = np.zeros((n, 2))
        for t in range(1, n):
            u = p[t - 1, 0] - beta * p[t - 1, 1]
            p[t] = p[t - 1] + np.array([a1, a2]) * u + e[t]
        b = np.polyfit(p[:, 1], p[:, 0], 1)[0]                      # Engle-Granger第一步
        u = p[:, 0] - b * p[:, 1]
        u = u - u.mean()
        dp, lag = np.diff(p, axis=0), u[:-1]
        alpha = (lag[:, None] * dp).sum(0) / (lag ** 2).sum()       # 两个方程的调整系数
        phi_direct = ar1_coef(u[None, :])[0]
        est.append((b, alpha[0], alpha[1], 1 + alpha[0] - b * alpha[1], phi_direct))
    m = np.mean(est, axis=0)
    print(f"A. 真实值: beta={beta}, alpha1={a1}, alpha2={a2}, phi={phi_true:.3f}, 半衰期={half_life(phi_true):.1f}日")
    print(f"   估计均值: beta={m[0]:.3f}, alpha1={m[1]:.4f}, alpha2={m[2]:.4f}, "
          f"由VECM推出的phi={m[3]:.4f}, 直接对价差做AR(1)的phi={m[4]:.4f}")
    print(f"   资产1承担的调整份额 |alpha1|/(|alpha1|+beta|alpha2|) = {abs(a1) / (abs(a1) + beta * abs(a2)):.2f}")


# ------------------------------------------------------------------ B. 半衰期的估计误差
def experiment_b(reps: int = 5000) -> None:
    rng = np.random.default_rng(1)
    print("\nB. 半衰期估计（真实phi=0.95，半衰期13.5日）与随机游走的误判")
    print(f"{'窗口':>6s}{'phi均值':>9s}{'半衰期中位数':>10s}{'10%分位':>8s}{'90%分位':>8s}{'phi>=1比例':>10s}"
          f"{'随机游走:半衰期<30日':>16s}{'<60日':>7s}")
    for w in (60, 126, 252, 504):
        e = rng.standard_normal((reps, w + 200))
        u = np.zeros_like(e)
        for t in range(1, e.shape[1]):
            u[:, t] = 0.95 * u[:, t - 1] + e[:, t]
        phi = ar1_coef(u[:, -w:])
        ok = (phi > 0) & (phi < 1)
        hl = half_life(phi[ok])
        rw = ar1_coef(np.cumsum(rng.standard_normal((reps, w)), axis=1))
        rw_hl = np.where((rw > 0) & (rw < 1), half_life(np.clip(rw, 1e-6, 1 - 1e-9)), np.inf)
        print(f"{w:6d}{phi.mean():9.3f}{np.median(hl):10.1f}{np.percentile(hl, 10):8.1f}{np.percentile(hl, 90):8.1f}"
              f"{np.mean(phi >= 1):10.3f}{np.mean(rw_hl < 30):16.2f}{np.mean(rw_hl < 60):7.2f}")


# ------------------------------------------------------------------ C. 回复速度、阈值与成本
def threshold_backtest(u: np.ndarray, sd: float, z_open: float) -> tuple[float, float, float]:
    """价差u（已知均值为0、平稳标准差sd）；|z|>z_open开仓，z穿越0平仓；返回年化净收益、年交易次数、平均持有日"""
    z = u / sd
    state, pnl, trades, held = 0.0, 0.0, 0, 0
    for t in range(len(u) - 1):
        new = state
        if state != 0 and z[t] * state >= 0:                       # 做空价差(state=-1)时z<=0即回归
            new = 0.0
        if new == 0 and abs(z[t]) > z_open:
            new = -np.sign(z[t])
        if new != state:
            pnl -= COST * abs(new - state)
            trades += new != 0
        held += new != 0
        pnl += new * (u[t + 1] - u[t])
        state = new
    years = len(u) / DAYS
    return pnl / years, trades / years, held / max(trades, 1)


def experiment_c(n_seeds: int = 100, years: int = 10) -> None:
    grid = (0.5, 1.0, 1.5, 2.0, 2.5)
    for sd in (0.02, 0.002):
        print(f"\nC. 平稳标准差{sd:.1%}的AR(1)价差（往返成本{2 * COST * 1e4:.0f}个基点，为标准差的{2 * COST / sd:.2f}倍）："
              "年化净收益(%) / 年交易次数 / 平均持有日")
        print(f"{'半衰期':>8s}" + "".join(f"{'z=' + str(z):>20s}" for z in grid))
        for hl in (5.0, 13.5, 40.0):
            phi = 0.5 ** (1 / hl)
            rows = {z: [] for z in grid}
            for seed in range(n_seeds):
                rng = np.random.default_rng(100 + seed)
                n = years * DAYS
                e = sd * np.sqrt(1 - phi ** 2) * rng.standard_normal(n)
                u = np.empty(n)
                u[0] = sd * rng.standard_normal()
                for t in range(1, n):
                    u[t] = phi * u[t - 1] + e[t]
                for z in grid:
                    rows[z].append(threshold_backtest(u, sd, z))
            line = f"{hl:8.1f}"
            for z in grid:
                m = np.mean(rows[z], axis=0)
                line += f"{100 * m[0]:9.2f}/{m[1]:5.1f}/{m[2]:4.0f}"
            print(line)


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
