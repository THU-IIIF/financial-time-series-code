"""
第8章 样本外评价与预测性能：一个"只在某一时期有效"的预测变量（模拟数据）

数据生成（日频，12年）：
  r_{t+1} = mu + beta_t * x_t + sigma_t * eps_{t+1},  x_t为持续性很强的AR(1)预测变量；
  beta_t只在第7、8年（高波动时期）不为零，其余时期预测变量没有任何信息。
评价：扩展窗口OLS预测 vs 历史均值基准（前3年为初始训练期），计算
  样本外R^2（总体与逐年）、累计误差平方差（CSSED）、DM检验与Clark-West检验、
  方向准确率与Pesaran-Timmermann检验、择时策略的经济表现；
  并在原假设（beta恒为0）与备择假设下各重复300次，比较DM与CW检验的拒绝率。
运行：python ch8_oos_eval_experiment.py   （约20秒）
"""
from __future__ import annotations

import numpy as np
from scipy import stats

DAYS_PER_YEAR = 252
YEARS = 12
TRAIN_YEARS = 3
REGIME_YEARS = (6, 8)          # 第7、8年（从0计数为6、7）预测变量有效
MU, BETA, PHI = 3e-4, 4e-3, 0.98
COST = 5e-4                    # 单边交易成本5个基点


def simulate(seed: int, beta: float = BETA) -> tuple[np.ndarray, np.ndarray]:
    """返回 x_t 与 r_{t+1}（同一行对齐：用第t行的x预测第t行的r）"""
    rng = np.random.default_rng(seed)
    n = YEARS * DAYS_PER_YEAR
    x = np.empty(n)
    x[0] = rng.standard_normal()
    shocks = rng.standard_normal(n) * np.sqrt(1 - PHI ** 2)
    for t in range(1, n):
        x[t] = PHI * x[t - 1] + shocks[t]
    year = np.arange(n) // DAYS_PER_YEAR
    regime = (year >= REGIME_YEARS[0]) & (year < REGIME_YEARS[1])
    sigma = np.where(regime, 0.02, 0.01)
    r_next = MU + beta * regime * x + sigma * rng.standard_normal(n)
    return x, r_next


def expanding_forecasts(x: np.ndarray, r: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray]:
    """第t行的预测只使用第0..t-1行（其标签r_{s+1}在t时刻已实现）"""
    n = len(r)
    cx, cr = np.cumsum(x), np.cumsum(r)
    cxx, cxr = np.cumsum(x * x), np.cumsum(x * r)
    t = np.arange(start, n)
    m = t.astype(float)                                   # 训练样本数（行0..t-1）
    sx, sr, sxx, sxr = cx[t - 1], cr[t - 1], cxx[t - 1], cxr[t - 1]
    b = (sxr - sx * sr / m) / (sxx - sx ** 2 / m)
    a = sr / m - b * sx / m
    return sr / m, a + b * x[t]                           # 历史均值基准、OLS预测


def nw_tstat(d: np.ndarray, lags: int = 5) -> float:
    """均值为零原假设下的Newey-West t统计量"""
    n = len(d)
    u = d - d.mean()
    var = u @ u / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return float(d.mean() / np.sqrt(var / n))


def pesaran_timmermann(y: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    """方向准确率与PT统计量（原假设：预测方向与实际方向独立）；预测方向不变时返回nan"""
    up_y, up_f = y > 0, f > 0
    n, hit = len(y), float(np.mean(up_y == up_f))
    py, pf = up_y.mean(), up_f.mean()
    p_star = py * pf + (1 - py) * (1 - pf)
    v_hit = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * pf * (1 - pf) + (2 * pf - 1) ** 2 * py * (1 - py)) / n \
        + 4 * py * pf * (1 - py) * (1 - pf) / n ** 2
    denom = v_hit - v_star
    return hit, float((hit - p_star) / np.sqrt(denom)) if denom > 0 else float("nan")


def evaluate(seed: int, beta: float = BETA) -> dict[str, np.ndarray | float]:
    x, r = simulate(seed, beta)
    start = TRAIN_YEARS * DAYS_PER_YEAR
    bench, model = expanding_forecasts(x, r, start)
    y = r[start:]
    e0, e1 = y - bench, y - model
    d_mse = e0 ** 2 - e1 ** 2                                  # 正值表示模型更好
    d_cw = e0 ** 2 - (e1 ** 2 - (bench - model) ** 2)          # Clark-West调整
    year = np.arange(start, len(r)) // DAYS_PER_YEAR
    r2_year = np.array([1 - np.sum(e1[year == k] ** 2) / np.sum(e0[year == k] ** 2)
                        for k in np.unique(year)])
    hit_m, pt_m = pesaran_timmermann(y, model)
    hit_u, pt_u = pesaran_timmermann(y, np.ones_like(y))       # "永远看涨"
    w = (model > 0).astype(float)                              # 只做多择时：预测为正时持有
    turnover = np.abs(np.diff(np.r_[1.0, w]))
    net = w * y - COST * turnover
    sharpe = lambda z: float(np.mean(z) / np.std(z) * np.sqrt(DAYS_PER_YEAR))  # noqa: E731
    return {
        "r2": 1 - np.sum(e1 ** 2) / np.sum(e0 ** 2), "r2_year": r2_year,
        "cssed": np.cumsum(d_mse), "dm": nw_tstat(d_mse), "cw": nw_tstat(d_cw),
        "hit_model": hit_m, "pt_model": pt_m, "hit_up": hit_u, "pt_up": pt_u,
        "sharpe_bh": sharpe(y), "sharpe_gross": sharpe(w * y), "sharpe_net": sharpe(net),
        "in_market": float(w.mean()), "trades_per_year": float(turnover.sum() / (len(y) / DAYS_PER_YEAR)),
        "r2_ex_regime": 1 - np.sum(e1[(year < 6) | (year >= 8)] ** 2) / np.sum(e0[(year < 6) | (year >= 8)] ** 2),
    }


def main() -> None:
    # 展示用种子：在种子0-49中选取总体R2_OOS最接近中位数的一个，避免挑选"好看"的结果
    pilot = {seed: evaluate(seed) for seed in range(50)}
    med = np.median([v["r2"] for v in pilot.values()])
    seed = min(pilot, key=lambda k: abs(pilot[k]["r2"] - med))
    res = pilot[seed]
    print(f"展示种子 = {seed}")
    print(f"总体R2_OOS = {100 * res['r2']:.2f}%   剔除第7、8年后 = {100 * res['r2_ex_regime']:.2f}%")
    print("逐年R2_OOS(%)，第4-12年:", np.round(100 * res["r2_year"], 2))
    print(f"DM(NW) t = {res['dm']:.2f}   CW(NW) t = {res['cw']:.2f}   (单侧5%临界值1.645)")
    print(f"方向准确率：模型 {100 * res['hit_model']:.2f}% (PT={res['pt_model']:.2f})；"
          f"永远看涨 {100 * res['hit_up']:.2f}% (PT={res['pt_up']})")
    print(f"夏普比率：买入持有 {res['sharpe_bh']:.2f}，择时毛 {res['sharpe_gross']:.2f}，"
          f"择时净 {res['sharpe_net']:.2f}；持仓比例 {res['in_market']:.2f}，年换手 {res['trades_per_year']:.1f}")
    cssed = res["cssed"]
    step = 21
    pts = " ".join(f"({(3 * DAYS_PER_YEAR + i) / DAYS_PER_YEAR:.3f},{1e4 * cssed[i]:.3f})"
                   for i in range(0, len(cssed), step))
    with open("ch8_cssed_coords.txt", "w") as fh:
        fh.write(pts)

    print("\n300次重复：单侧5%水平的拒绝率")
    for label, beta in (("原假设 beta=0", 0.0), ("备择假设", BETA)):
        sims = [evaluate(seed, beta) for seed in range(100, 400)]
        dm = np.mean([s["dm"] > stats.norm.ppf(0.95) for s in sims])
        cw = np.mean([s["cw"] > stats.norm.ppf(0.95) for s in sims])
        pt = np.mean([s["pt_model"] > stats.norm.ppf(0.95) for s in sims])
        r2pos = np.mean([s["r2"] > 0 for s in sims])
        r2med = np.median([s["r2"] for s in sims])
        share = np.mean([s["r2_ex_regime"] < 0 for s in sims])
        sr_net = np.mean([s["sharpe_net"] - s["sharpe_bh"] for s in sims])
        print(f"{label:12s} DM {dm:.3f}  CW {cw:.3f}  PT {pt:.3f}  R2>0比例 {r2pos:.3f}  "
              f"R2中位数 {100 * r2med:.3f}%  剔除有效期后R2<0比例 {share:.3f}  净夏普-买入持有 {sr_net:.3f}")


if __name__ == "__main__":
    main()
