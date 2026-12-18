"""
第8章 预测评价与经济评价：统计排序与经济排序何时不一致（模拟数据）

日收益 r_{t+1} = mu + beta x_t + sigma eps，真实日度R^2为0.5%。比较四种预测：
  历史均值；扩展窗口OLS；把OLS预测相对均值的偏离放大3倍（方向与排序不变、尺度错误）；
  历史均值加独立噪声（同样的尺度误差、但没有信息）。
两种仓位规则：方向规则（预测为正时持有，否则空仓）与均值-方差规则 w = clip(r_hat/(gamma sigma^2), 0, 1.5)。
评价：样本外R^2、方向准确率、扣除成本的夏普比率、确定性等价收益（CER）相对买入持有的增量、
      换手率、最大回撤、对买入持有收益回归的alpha；并检验夏普比率标准误的近似公式。
运行：python ch8_economic_eval_experiment.py   （约20秒）
"""
from __future__ import annotations

import numpy as np

DAYS = 252
TRAIN_YEARS, TEST_YEARS = 5, 10
MU, SIGMA, PHI, R2_TRUE = 3e-4, 0.01, 0.95, 0.005
GAMMA, W_MAX, COST = 3.0, 1.5, 5e-4
MODELS = ("历史均值", "OLS", "OLS放大3倍", "均值+噪声")


def simulate(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = (TRAIN_YEARS + TEST_YEARS) * DAYS
    x = np.empty(n)
    x[0] = rng.standard_normal()
    e = rng.standard_normal(n) * np.sqrt(1 - PHI ** 2)
    for t in range(1, n):
        x[t] = PHI * x[t - 1] + e[t]
    beta = SIGMA * np.sqrt(R2_TRUE / (1 - R2_TRUE))
    return x, MU + beta * x + SIGMA * rng.standard_normal(n)      # 第t行存放r_{t+1}


def forecasts(x: np.ndarray, r: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    start = TRAIN_YEARS * DAYS
    t = np.arange(start, len(r))
    m = t.astype(float)
    cx, cr, cxx, cxr = (np.cumsum(v)[t - 1] for v in (x, r, x * x, x * r))
    b = (cxr - cx * cr / m) / (cxx - cx ** 2 / m)
    mean = cr / m
    ols = (cr - b * cx) / m + b * x[t]
    noise_sd = 2 * np.std(ols - mean)                              # 与"放大3倍"的额外偏离同量级
    return {"历史均值": mean, "OLS": ols, "OLS放大3倍": mean + 3 * (ols - mean),
            "均值+噪声": mean + noise_sd * rng.standard_normal(len(t))}


def max_drawdown(ret: np.ndarray) -> float:
    wealth = np.cumprod(1 + ret)
    return float(np.max(1 - wealth / np.maximum.accumulate(wealth)))


def performance(w: np.ndarray, y: np.ndarray) -> dict[str, float]:
    turnover = np.abs(np.diff(np.r_[w[0], w]))
    net = w * y - COST * turnover
    mu, sd = net.mean() * DAYS, net.std(ddof=1) * np.sqrt(DAYS)
    slope = np.cov(net, y)[0, 1] / np.var(y, ddof=1)
    resid = net - net.mean() - slope * (y - y.mean())
    alpha = net.mean() - slope * y.mean()
    resid_sd = resid.std(ddof=2)
    alpha_t = alpha / (resid_sd / np.sqrt(len(y))) if resid_sd > 1e-12 else 0.0
    return {"sharpe": mu / sd if sd > 0 else 0.0, "cer": mu - 0.5 * GAMMA * sd ** 2, "turnover": turnover.sum() / TEST_YEARS,
            "mdd": max_drawdown(net), "alpha_t": alpha_t, "alpha": alpha * DAYS}


def run_seed(seed: int) -> dict[str, dict[str, float]]:
    x, r = simulate(seed)
    fc = forecasts(x, r, np.random.default_rng(10_000 + seed))
    y = r[TRAIN_YEARS * DAYS:]
    sse0 = np.sum((y - fc["历史均值"]) ** 2)
    hold = performance(np.ones_like(y), y)
    out = {"买入持有": {"sharpe": hold["sharpe"], "cer": hold["cer"], "mdd": hold["mdd"]}}
    for name, f in fc.items():
        sign = performance((f > 0).astype(float), y)
        mv = performance(np.clip(f / (GAMMA * SIGMA ** 2), 0, W_MAX), y)
        out[name] = {
            "r2": 1 - np.sum((y - f) ** 2) / sse0, "da": np.mean((f > 0) == (y > 0)),
            "sign_sharpe": sign["sharpe"], "sign_dcer": sign["cer"] - hold["cer"], "sign_to": sign["turnover"],
            "sign_mdd": sign["mdd"], "sign_alpha_t": sign["alpha_t"],
            "mv_sharpe": mv["sharpe"], "mv_dcer": mv["cer"] - hold["cer"], "mv_to": mv["turnover"],
            "mv_mdd": mv["mdd"], "mv_alpha_t": mv["alpha_t"],
        }
    return out


def main(n_seeds: int = 200) -> None:
    res = [run_seed(s) for s in range(n_seeds)]
    hold_sr = np.array([r["买入持有"]["sharpe"] for r in res])
    print(f"买入持有：夏普 {hold_sr.mean():.2f}，CER {100 * np.mean([r['买入持有']['cer'] for r in res]):.2f}%，"
          f"最大回撤 {100 * np.mean([r['买入持有']['mdd'] for r in res]):.1f}%")
    cols = ("r2", "da", "sign_sharpe", "sign_dcer", "sign_to", "sign_mdd", "mv_sharpe", "mv_dcer", "mv_to", "mv_mdd")
    scale = {"r2": 100, "da": 100, "sign_dcer": 100, "mv_dcer": 100, "sign_mdd": 100, "mv_mdd": 100}
    print(f"{'':12s}" + "".join(f"{c:>12s}" for c in cols))
    for name in MODELS:
        vals = [scale.get(c, 1) * np.mean([r[name][c] for r in res]) for c in cols]
        print(f"{name:10s}" + "".join(f"{v:12.2f}" for v in vals))
    print("\nalpha的t统计量>1.96的比例（方向规则 / 均值-方差规则）与夏普比率高于买入持有的比例：")
    for name in MODELS[1:]:
        a1 = np.mean([r[name]["sign_alpha_t"] > 1.96 for r in res])
        a2 = np.mean([r[name]["mv_alpha_t"] > 1.96 for r in res])
        b1 = np.mean([r[name]["sign_sharpe"] > r["买入持有"]["sharpe"] for r in res])
        b2 = np.mean([r[name]["mv_sharpe"] > r["买入持有"]["sharpe"] for r in res])
        print(f"  {name:10s} alpha显著 {a1:.2f} / {a2:.2f}   夏普更高 {b1:.2f} / {b2:.2f}")
    sr = np.array([r["OLS"]["mv_sharpe"] for r in res])
    for label, v in (("买入持有", hold_sr), ("OLS均值-方差", sr)):
        lo = np.sqrt((1 + 0.5 * v.mean() ** 2) / TEST_YEARS)
        print(f"夏普比率（{label}）：均值 {v.mean():.2f}，{n_seeds}个种子间标准差 {v.std(ddof=1):.3f}，"
              f"近似公式 {lo:.3f}")
    diff = sr - hold_sr
    print(f"夏普差（OLS均值-方差 - 买入持有）：均值 {diff.mean():.2f}，标准差 {diff.std(ddof=1):.3f}，"
          f"差为正的比例 {np.mean(diff > 0):.2f}")


if __name__ == "__main__":
    main()
