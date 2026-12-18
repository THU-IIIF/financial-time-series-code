"""
第8章 Walk-forward与滚动回测：三个模拟实验

A. 窗口与再训练频率：系数缓慢漂移的预测关系，比较不同窗口长度W与再训练间隔K的样本外R^2，
   并比较"事后挑选最优(W,K)"与"Walk-forward地选择窗口"的差别；
B. 多步标签重叠：h=20日累计收益、预测变量没有任何信息，训练集若不截去最后h-1个
   标签尚未实现的样本，k近邻模型会得到虚假的正R^2；
C. 执行时点：收盘价含买卖价差噪声时，以"产生信号的同一收盘价"成交会制造虚假的反转收益。
运行：python ch8_walkforward_experiment.py   （约3分钟）
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

DAYS = 252
WINDOWS = {"1年": 252, "3年": 756, "5年": 1260, "扩展": None}
REFITS = {"每日": 1, "每周": 5, "每月": 21, "每季": 63}


# ------------------------------------------------------------------ 通用工具
def ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.standard_normal()
    e = rng.standard_normal(n) * np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def r2_oos(y: np.ndarray, pred: np.ndarray, bench: np.ndarray) -> float:
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - bench) ** 2))


# ------------------------------------------------------------------ A. 窗口与再训练频率
def simulate_drift(seed: int, years: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """r_{t+1} = beta_t x_t + 0.01 eps；beta_t为缓慢漂移的均值回复过程（第t行存放r_{t+1}）"""
    rng = np.random.default_rng(seed)
    n = years * DAYS
    x = ar1(rng, n, 0.95)
    beta = 0.0015 * ar1(rng, n, 1 - 1 / (2 * DAYS))       # 半衰期约一年
    return x, beta * x + 0.01 * rng.standard_normal(n)


def rolling_ols(x: np.ndarray, y: np.ndarray, window: int | None) -> tuple[np.ndarray, np.ndarray]:
    """coef[t]为只用第0..t-1行估计的截距与斜率（窗口为None时为扩展窗口）"""
    c = [np.r_[0.0, np.cumsum(v)] for v in (np.ones_like(x), x, y, x * x, x * y)]
    t = np.arange(len(x))
    lo = np.zeros_like(t) if window is None else np.maximum(t - window, 0)
    n, sx, sy, sxx, sxy = (ci[t] - ci[lo] for ci in c)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (sxy - sx * sy / n) / (sxx - sx ** 2 / n)
        a = (sy - b * sx) / n
    return a, b


def walk_forward_ols(x: np.ndarray, y: np.ndarray, window: int | None, refit: int,
                     start: int) -> np.ndarray:
    """在start, start+K, ...重新估计，两次重估之间沿用上次的系数"""
    a, b = rolling_ols(x, y, window)
    t = np.arange(start, len(x))
    tau = start + (t - start) // refit * refit                   # 最近一次重估时点
    return a[tau] + b[tau] * x[t]


def experiment_a(seeds: range) -> None:
    start = 5 * DAYS
    grid = {(w, k): [] for w in WINDOWS for k in REFITS}
    hindsight, adaptive, default = [], [], []
    for seed in seeds:
        x, y = simulate_drift(seed)
        bench = (np.cumsum(y) / np.arange(1, len(y) + 1))[start - 1:-1]  # 扩展窗口历史均值
        yt = y[start:]
        preds = {}
        for wname, w in WINDOWS.items():
            for kname, k in REFITS.items():
                preds[(wname, kname)] = walk_forward_ols(x, y, w, k, start)
                grid[(wname, kname)].append(r2_oos(yt, preds[(wname, kname)], bench))
        scores = {key: grid[key][-1] for key in grid}
        hindsight.append(max(scores.values()))
        default.append(scores[("3年", "每月")])
        # Walk-forward地选择窗口：每年初按此前已实现的样本外误差选择窗口（每月重估）
        cands = {w: preds[(w, "每月")] for w in WINDOWS}
        sq = {w: np.cumsum((yt - p) ** 2) for w, p in cands.items()}
        chosen = np.empty_like(yt)
        for i in range(len(yt)):
            year_start = i // DAYS * DAYS
            if year_start == 0:
                best = "3年"
            else:
                best = min(cands, key=lambda w: sq[w][year_start - 1])
            chosen[i] = cands[best][i]
        adaptive.append(r2_oos(yt, chosen, bench))
    print(f"A. 样本外R2(%)：行=窗口，列=再训练间隔（均值，种子数{len(seeds)}）")
    print("      " + "".join(f"{k:>8s}" for k in REFITS))
    for w in WINDOWS:
        print(f"{w:6s}" + "".join(f"{100 * np.mean(grid[(w, k)]):8.2f}" for k in REFITS))
    sd = {key: 100 * np.std(v, ddof=1) for key, v in grid.items()}
    print(f"   各格种子间标准差范围: {min(sd.values()):.2f} - {max(sd.values()):.2f}")
    print(f"   事后挑选16格中最优: {100 * np.mean(hindsight):.2f}  预设(3年,每月): {100 * np.mean(default):.2f}"
          f"  Walk-forward选窗口(每月): {100 * np.mean(adaptive):.2f}")
    win = np.mean(np.array(adaptive) > np.array(default))
    print(f"   Walk-forward选窗口优于预设的种子比例: {win:.2f}")


# ------------------------------------------------------------------ B. 多步标签重叠
def experiment_b(seeds: range, h: int = 20, window: int = 1260, refit: int = 1) -> None:
    res = {"截去h-1个样本": [], "未截去": []}
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        n = 15 * DAYS
        x = np.column_stack([ar1(rng, n, 0.99), ar1(rng, n, 0.95)])   # 两个持续性很强、但无信息的变量
        r = 0.01 * rng.standard_normal(n + h)
        y = np.array([r[t + 1:t + 1 + h].sum() for t in range(n)])    # 第t行标签：r_{t+1}+...+r_{t+h}
        start = 5 * DAYS
        preds = {k: np.full(n, np.nan) for k in res}
        for tau in range(start, n - h, refit):
            test = np.arange(tau, min(tau + refit, n - h))
            for name, end in (("截去h-1个样本", tau - h + 1), ("未截去", tau)):
                train = np.arange(max(0, end - window), end)            # 第s行标签在s+h时刻实现
                model = KNeighborsRegressor(n_neighbors=50).fit(x[train], y[train])
                preds[name][test] = model.predict(x[test])
        valid = ~np.isnan(preds["未截去"])
        bench = np.zeros(valid.sum())                                     # 真实条件均值为0
        for name in res:
            res[name].append(r2_oos(y[valid], preds[name][valid], bench))
    gap = np.array(res["未截去"]) - np.array(res["截去h-1个样本"])
    print(f"\nB. h={h}日累计收益、变量无信息、kNN、每{refit}日重估（种子数{len(seeds)}）")
    for name, v in res.items():
        print(f"   {name:10s} R2_OOS 均值 {100 * np.mean(v):6.2f}%  标准差 {100 * np.std(v, ddof=1):.2f}%"
              f"  为正的比例 {np.mean(np.array(v) > 0):.2f}")
    print(f"   未截去-截去：均值 {100 * gap.mean():.2f}个百分点，最小 {100 * gap.min():.2f}")


# ------------------------------------------------------------------ C. 执行时点
def experiment_c(seeds: range, noise: float = 0.005, cost: float = 0.0005) -> None:
    out = {"同一收盘价成交": [], "次日收盘价成交": [], "次日收盘成交(扣成本)": []}
    for seed in seeds:
        rng = np.random.default_rng(2000 + seed)
        n = 10 * DAYS
        p_true = np.cumsum(0.01 * rng.standard_normal(n))
        close = p_true + noise * rng.standard_normal(n)                # 收盘价含买卖价差噪声
        r = np.diff(close)                                              # r[t] = c_{t+1}-c_t
        w = -np.sign(r[:-2])                                            # 根据c_t-c_{t-1}形成的反转信号
        same = w * r[1:-1]                                              # 假设在c_t成交，持有至c_{t+1}
        lag = w * r[2:]                                                 # 在c_{t+1}成交，持有至c_{t+2}
        lag_net = lag - cost * np.abs(np.diff(np.r_[0.0, w]))
        for name, z in zip(out, (same, lag, lag_net)):
            out[name].append(np.mean(z) / np.std(z) * np.sqrt(DAYS))
    print(f"\nC. 收盘价噪声{noise:.1%}、日波动1%、反转信号（种子数{len(seeds)}）：年化夏普比率")
    for name, v in out.items():
        print(f"   {name:16s} {np.mean(v):6.2f} ({np.std(v, ddof=1):.2f})")


def main() -> None:
    experiment_a(range(50))
    experiment_b(range(20))
    experiment_c(range(50))


if __name__ == "__main__":
    main()
