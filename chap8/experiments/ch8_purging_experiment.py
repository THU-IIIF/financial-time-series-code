"""
第8章 Purging与Embargo：交叉验证得分的虚高与修正（模拟数据）

两个数据生成过程，标签均覆盖未来h=20个交易日：
  (1) 收益标签：20日累计收益，两个持续性很强但完全没有信息的特征（真实R^2不可能为正）；
  (2) 波动标签：未来20日对数实现方差，特征为过去5日与20日对数实现方差（波动具有持续性，确有可预测性）。
用k近邻模型比较五种评价方式给出的R^2：
  随机K折、连续K折（不清除）、Purged K折、Purged K折+Embargo，以及作为参照的Walk-forward。
并比较按不同交叉验证方式选择超参数k之后的Walk-forward表现。
运行：python ch8_purging_experiment.py   （约3分钟）
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

H, N_OBS, N_FOLDS, EMBARGO = 20, 2520, 5, 60
K_GRID = (5, 20, 50, 150)
SCHEMES = ("随机K折", "连续K折", "Purged K折", "Purged+Embargo")


def ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.standard_normal()
    e = rng.standard_normal(n) * np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def make_data(kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """第t行：特征只用t及以前的信息，标签覆盖(t, t+H]"""
    rng = np.random.default_rng(seed)
    burn = 60
    n = N_OBS + burn + H
    if kind == "return":
        r = 0.01 * rng.standard_normal(n)
        x = np.column_stack([ar1(rng, n, 0.99), ar1(rng, n, 0.95)])
        y = np.array([r[t + 1:t + 1 + H].sum() for t in range(burn, burn + N_OBS)])
        return x[burn:burn + N_OBS], y
    log_vol = np.log(0.01) + 0.5 * ar1(rng, n, 0.98)
    r2 = (np.exp(log_vol) * rng.standard_normal(n)) ** 2
    c = np.r_[0.0, np.cumsum(r2)]
    past = lambda t, w: np.log(c[t + 1] - c[t + 1 - w])            # noqa: E731  (t-w, t]
    rows = np.arange(burn, burn + N_OBS)
    x = np.column_stack([past(rows, 5), past(rows, 20)])
    y = np.log(c[rows + 1 + H] - c[rows + 1])                       # (t, t+H]
    return x, y


def cv_splits(n: int, scheme: str, rng: np.random.Generator,
              n_folds: int = N_FOLDS) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n)
    if scheme == "随机K折":
        fold = rng.permutation(n) % n_folds
        for k in range(n_folds):
            yield idx[fold != k], idx[fold == k]
        return
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        test = idx[a:b]
        if scheme == "连续K折":
            keep = (idx < a) | (idx >= b)
        else:                                      # 清除标签区间与测试块重叠的训练样本
            gap = EMBARGO if scheme == "Purged+Embargo" else 0
            keep = (idx <= a - H) | (idx >= b + H - 1 + gap)
        yield idx[keep], test


def r2(y: np.ndarray, pred: np.ndarray, bench: float | np.ndarray) -> float:
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - bench) ** 2))


def cv_score(x: np.ndarray, y: np.ndarray, scheme: str, k: int, seed: int,
             n_folds: int = N_FOLDS) -> float:
    """把各折的验证集预测合并后计算一个R^2（基准为各折训练集均值）"""
    rng = np.random.default_rng(seed)
    pred, bench = np.empty(len(y)), np.empty(len(y))
    for train, test in cv_splits(len(y), scheme, rng, n_folds):
        model = KNeighborsRegressor(n_neighbors=k).fit(x[train], y[train])
        pred[test], bench[test] = model.predict(x[test]), y[train].mean()
    return r2(y, pred, bench)


def walk_forward_score(x: np.ndarray, y: np.ndarray, k: int, start: int, refit: int = 21) -> float:
    """扩展窗口Walk-forward：训练集截止于tau-H"""
    pred, bench = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tau in range(start, len(y), refit):
        train = np.arange(0, tau - H + 1)
        test = np.arange(tau, min(tau + refit, len(y)))
        model = KNeighborsRegressor(n_neighbors=k).fit(x[train], y[train])
        pred[test], bench[test] = model.predict(x[test]), y[train].mean()
    m = ~np.isnan(pred)
    return r2(y[m], pred[m], bench[m])


def main(seeds: range = range(20)) -> None:
    fold_grid = (5, 20, 60, 250)
    n_dev = N_OBS // 2                                         # 前一半用于交叉验证与选参
    for kind, title in (("return", "(1) 收益标签（特征无信息）"), ("vol", "(2) 波动标签（确有可预测性）")):
        by_folds = {(s, nf): [] for s in SCHEMES for nf in fold_grid}
        cv = {s: {k: [] for k in K_GRID} for s in SCHEMES}
        wf = {k: [] for k in K_GRID}
        chosen = {s: [] for s in SCHEMES}
        chosen_k = {s: [] for s in SCHEMES}
        for seed in seeds:
            x, y = make_data(kind, seed)
            xd, yd = x[:n_dev], y[:n_dev]
            for s in SCHEMES:
                for nf in fold_grid:
                    by_folds[(s, nf)].append(cv_score(xd, yd, s, 50, seed, nf))
            for k in K_GRID:
                wf[k].append(walk_forward_score(x, y, k, start=n_dev))
                for s in SCHEMES:
                    cv[s][k].append(cv_score(xd, yd, s, k, seed, 60))
            for s in SCHEMES:
                best = max(K_GRID, key=lambda k: cv[s][k][-1])
                chosen_k[s].append(best)
                chosen[s].append(wf[best][-1])
        print(f"\n{title}：交叉验证R2(%)，k=50，{len(seeds)}个种子均值；列为折数")
        print(f"{'':16s}" + "".join(f"{nf:>9d}" for nf in fold_grid))
        for s in SCHEMES:
            print(f"{s:14s}" + "".join(f"{100 * np.mean(by_folds[(s, nf)]):9.2f}" for nf in fold_grid))
        print(f"  Walk-forward参照（后一半样本，k=50）: {100 * np.mean(wf[50]):.2f}")
        print("  60折交叉验证R2(%)，列为k：" + "".join(f"{k:>9d}" for k in K_GRID))
        for s in SCHEMES:
            print(f"    {s:14s}        " + "".join(f"{100 * np.mean(cv[s][k]):9.2f}" for k in K_GRID))
        print(f"    {'Walk-forward':14s}        " + "".join(f"{100 * np.mean(wf[k]):9.2f}" for k in K_GRID))
        print("  按各方式（60折）选k后的Walk-forward R2(%)、选中k的中位数、选中最小k=5的比例：")
        for s in SCHEMES:
            print(f"    {s:14s} {100 * np.mean(chosen[s]):8.2f}   {int(np.median(chosen_k[s])):4d}"
                  f"   {np.mean(np.array(chosen_k[s]) == K_GRID[0]):.2f}")
    idx = np.arange(n_dev)
    for nf in (5, 60):
        edges = np.linspace(0, n_dev, nf + 1).astype(int)
        kept = {g: np.mean([np.sum((idx <= a - H) | (idx >= b + H - 1 + g))
                            for a, b in zip(edges[:-1], edges[1:])]) for g in (0, EMBARGO)}
        print(f"{nf}折每折训练样本数：连续K折 {n_dev * (nf - 1) / nf:.0f}，Purged {kept[0]:.0f}，"
              f"Purged+Embargo {kept[EMBARGO]:.0f}")


if __name__ == "__main__":
    main()
