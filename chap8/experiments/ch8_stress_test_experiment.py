"""
第8章 压力测试与情景分析：估值映射、联合冲击、历史情景、反向压力测试与流动性（模拟数据）

示例组合（初始价值约100）：股票60、债券40（修正久期7、凸性60），并卖出覆盖全部股票持仓的
3个月期、行权价90的看跌期权。风险因子为股票收益率、收益率曲线平移、隐含波动率变化。
  A. 单因子与联合情景下的损失：Delta近似、Delta-Gamma近似与完全重估；与10日VaR、ES比较；
  B. 历史情景：在带有压力状态的模拟因子历史上，寻找对当前组合最不利的10日窗口并重放；
  C. 反向压力测试：在给定损失阈值下求马氏距离最小（最"合理"）的情景；
  D. 压力状态下减仓的交易成本。
依赖同目录下的 ch8_var_experiment.py（Black-Scholes定价函数）。
运行：python ch8_stress_test_experiment.py   （约1分钟）
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from ch8_var_experiment import bs_price

S0, VOL0, STRIKE, TAU = 100.0, 0.20, 90.0, 0.25
N_STOCK, BOND, DUR, CONVEX = 0.6, 40.0, 7.0, 60.0
HORIZON = 10                                              # 持有期（交易日）
NAMES = ("股票收益率", "利率变化", "隐含波动率变化")


def covariance(stress: bool) -> np.ndarray:
    """10日因子变化的协方差矩阵：正常状态与压力状态"""
    if stress:
        sd = np.array([0.080, 0.0040, 0.075])
        corr = np.array([[1.0, -0.4, -0.8], [-0.4, 1.0, 0.3], [-0.8, 0.3, 1.0]])
    else:
        sd = np.array([0.032, 0.0016, 0.030])
        corr = np.array([[1.0, 0.3, -0.7], [0.3, 1.0, -0.2], [-0.7, -0.2, 1.0]])
    return corr * np.outer(sd, sd)


def value(f: np.ndarray, n_put: float = N_STOCK) -> np.ndarray:
    """组合价值；f的最后一维为(股票收益率, 利率变化, 隐含波动率变化)，支持批量情景"""
    f = np.atleast_2d(f)
    s = S0 * (1 + f[:, 0])
    vol = np.maximum(VOL0 + f[:, 2], 0.05)
    bond = BOND * (1 - DUR * f[:, 1] + 0.5 * CONVEX * f[:, 1] ** 2)
    return N_STOCK * s + bond - n_put * bs_price(s, STRIKE, TAU, vol, call=False)


def loss(f: np.ndarray, n_put: float = N_STOCK) -> np.ndarray:
    return value(np.zeros(3), n_put) - value(f, n_put)


def sensitivities(n_put: float = N_STOCK) -> tuple[np.ndarray, np.ndarray]:
    """数值差分得到的一阶敏感度delta与二阶敏感度矩阵gamma（对三个因子）"""
    h = np.array([1e-3, 1e-5, 1e-3])
    eye = np.eye(3)
    v = lambda x: float(value(x, n_put)[0])               # noqa: E731
    delta = np.array([(v(h[i] * eye[i]) - v(-h[i] * eye[i])) / (2 * h[i]) for i in range(3)])
    gamma = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            gamma[i, j] = (v(h[i] * eye[i] + h[j] * eye[j]) - v(h[i] * eye[i] - h[j] * eye[j])
                           - v(-h[i] * eye[i] + h[j] * eye[j]) + v(-h[i] * eye[i] - h[j] * eye[j])) / (4 * h[i] * h[j])
    return delta, gamma


def experiment_a() -> None:
    delta, gamma = sensitivities()
    print(f"A. 初始价值 {float(value(np.zeros(3))[0]):.2f}；delta = {np.round(delta, 2)}；"
          f"gamma对角 = {np.round(np.diag(gamma), 1)}")
    rng = np.random.default_rng(0)
    for stress in (False, True):
        cov = covariance(stress)
        sims = rng.multivariate_normal(np.zeros(3), cov, 400_000)
        ls = loss(sims)
        var = np.quantile(ls, 0.99)
        es = ls[ls >= var].mean()
        dn = 2.326 * np.sqrt(delta @ cov @ delta)
        print(f"   {'压力' if stress else '正常'}协方差下10日99%: Delta-正态VaR {dn:.2f}，完全重估VaR {var:.2f}，ES {es:.2f}")
    scen = {"S1 股票-20%": (-0.20, 0, 0), "S2 利率+150bp": (0, 0.015, 0), "S3 波动率+20点": (0, 0, 0.20),
            "S4 避险型: 股-20%,利率-50bp,波动+20": (-0.20, -0.005, 0.20),
            "S5 股债双杀: 股-20%,利率+150bp,波动+20": (-0.20, 0.015, 0.20)}
    inv = np.linalg.inv(covariance(True))
    print("   情景: Delta近似 / Delta-Gamma / 完全重估 / 无期权组合的完全重估 / 压力协方差下的马氏距离")
    for name, f in scen.items():
        f = np.array(f, dtype=float)
        l1 = -delta @ f
        l2 = l1 - 0.5 * f @ gamma @ f
        print(f"   {name:34s}{l1:7.2f}{l2:8.2f}{float(loss(f)[0]):8.2f}{float(loss(f, 0.0)[0]):8.2f}"
              f"{np.sqrt(f @ inv @ f):7.2f}")
    print("   股票冲击曲线（波动率按每跌1%上升1点联动）：冲击 / Delta近似 / 仅股价重估 / 股价与波动率联合重估")
    for shock in (0, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30):
        f1, f2 = np.array([shock, 0, 0]), np.array([shock, 0, -shock])
        print(f"   {shock:6.2f}{-delta @ f1:8.2f}{float(loss(f1)[0]):8.2f}{float(loss(f2)[0]):8.2f}")


def simulate_history(seed: int, n: int = 2520) -> tuple[np.ndarray, np.ndarray]:
    """日度因子变化：正常与压力两个状态的马尔可夫切换（进入概率1/500，退出概率1/40）"""
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=bool)
    for t in range(1, n):
        state[t] = rng.random() < ((1 - 1 / 40) if state[t - 1] else 1 / 500)
    chol = [np.linalg.cholesky(covariance(s) / HORIZON) for s in (False, True)]
    z = rng.standard_normal((n, 3))
    return np.where(state[:, None], z @ chol[1].T, z @ chol[0].T), state


def window_shocks(daily: np.ndarray) -> np.ndarray:
    """所有重叠10日窗口的累计因子变化（股票为复利收益率，其余为累加）"""
    c = np.cumsum(np.column_stack([np.log1p(daily[:, 0]), daily[:, 1], daily[:, 2]]), axis=0)
    d = c[HORIZON:] - c[:-HORIZON]
    d[:, 0] = np.expm1(d[:, 0])
    return d


def experiment_b(seeds: range = range(20)) -> None:
    rows = []
    for seed in seeds:
        daily, state = simulate_history(seed)
        w = window_shocks(daily)
        ls, ls0 = loss(w), loss(w, 0.0)
        i = int(np.argmax(ls))
        rows.append((np.quantile(ls, 0.99), ls.max(), ls0.max(), ls0[i], int(np.argmax(ls0)) == i, state.mean()))
        if seed == 0:
            print(f"\nB. 种子0：对当前组合最不利的10日窗口的因子变化 {np.round(w[i], 4)}，"
                  f"损失 {ls[i]:.2f}；同一窗口作用于无期权组合 {ls0[i]:.2f}")
    m = np.mean(np.array(rows, dtype=float), axis=0)
    print(f"   {len(seeds)}条模拟历史的均值：10日99%历史模拟VaR {m[0]:.2f}；最差窗口损失 {m[1]:.2f}"
          f"（无期权组合自身的最差窗口 {m[2]:.2f}）；压力状态占比 {m[5]:.3f}")
    print(f"   两个组合的最差窗口相同的比例 {m[4]:.2f}")


def reverse_stress(target: float, cov: np.ndarray, n_put: float = N_STOCK) -> tuple[np.ndarray, float]:
    """在loss(f) >= target的约束下最小化马氏距离；多个初值取最优"""
    inv = np.linalg.inv(cov)
    sd = np.sqrt(np.diag(cov))
    best = None
    for start in ((-2, 0, 2), (-2, 2, 2), (-1, 3, 0), (-3, -1, 3), (0, 4, 0)):
        res = optimize.minimize(lambda u: (u * sd) @ inv @ (u * sd), np.array(start, dtype=float), method="SLSQP",
                                constraints={"type": "ineq", "fun": lambda u: float(loss(u * sd, n_put)[0]) - target})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    return best.x * sd, float(np.sqrt(best.fun))


def experiment_c() -> None:
    cov = covariance(True)
    delta, _ = sensitivities()
    print("\nC. 反向压力测试（压力协方差）：损失阈值 / 情景(股票, 利率, 波动率) / 马氏距离")
    for target in (10.0, 15.0, 20.0):
        f, dist = reverse_stress(target, cov)
        lin = -target * cov @ delta / (delta @ cov @ delta)
        print(f"   L*={target:4.0f}  完全重估: {np.round(f, 4)}  d={dist:.2f} | 线性近似解: {np.round(lin, 4)}"
              f"  d={target / np.sqrt(delta @ cov @ delta):.2f}，其完全重估损失 {float(loss(lin)[0]):.2f}")
    f0, d0 = reverse_stress(15.0, cov, 0.0)
    print(f"   无期权组合 L*=15: {np.round(f0, 4)}  d={d0:.2f}")


def experiment_d() -> None:
    f = np.array([-0.20, 0.015, 0.20])
    s, vol = S0 * (1 + f[0]), VOL0 + f[2]
    put0 = float(bs_price(np.array(S0), STRIKE, TAU, VOL0, call=False))
    put1 = float(bs_price(np.array(s), STRIKE, TAU, vol, call=False))
    print(f"\nD. 情景S5下的减仓成本（卖出一半股票、买回全部期权）：期权价格 {put0:.2f} -> {put1:.2f}")
    for name, eq_cost, opt_cost in (("正常成本参数", 0.0005, 0.02), ("压力成本参数", 0.0040, 0.15)):
        c_eq = eq_cost * 0.5 * N_STOCK * s
        c_opt = opt_cost * N_STOCK * put1
        print(f"   {name}: 股票 {c_eq:.3f} + 期权 {c_opt:.3f} = {c_eq + c_opt:.3f}；"
              f"净损失 {float(loss(f)[0]) + c_eq + c_opt:.2f}（估值损失 {float(loss(f)[0]):.2f}）")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
    experiment_d()
