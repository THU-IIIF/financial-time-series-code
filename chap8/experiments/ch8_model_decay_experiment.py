"""
第8章 模型失效与动态调整：结构突变下的监测、重训练、模型组合与风险调整（模拟数据）

面板数据：每日N只资产、K个特征，标准化收益 r[i,t+1] = x[i,t]'beta_t + eps，beta_t分段不变，
在随机时点发生突变（平均约两年一次），突变后只保留一部分旧系数。模型为窗口内的混合OLS。
  A. 监测：对运行中模型的每日IC做CUSUM，比较不同阈值下的误报频率与发现突变的延迟，
     并与"60日平均IC为负"的简单规则比较；
  B. 更新方式：静态、扩展窗口、不同长度的滚动窗口、CUSUM触发的重训练、等权与动态加权的
     模型组合，以及已知突变时点的理想情形；
  C. 风险调整：按近期IC缩放仓位对夏普比率与最大回撤的影响；
  D. 输入分布变化：群体稳定性指标PSI的数值例子。
运行：python ch8_model_decay_experiment.py   （约2分钟；生成 ch8_model_decay_path.csv）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N, K, T = 100, 5, 3780                    # 资产数、特征数、交易日（15年）
IC0, RHO = 0.05, 0.3                      # 真实IC水平；突变后新旧系数的相关系数
INIT, REFIT = 500, 21                     # 初始训练期；常规重训练间隔
WINDOWS = (125, 250, 500, 1000)
DAYS = 252


def simulate(seed: int, break_rate: float = 1 / 500) -> dict:
    rng = np.random.default_rng(seed)
    unit = lambda v: v / np.linalg.norm(v)                         # noqa: E731
    beta = np.empty((T, K))
    b = IC0 * unit(rng.standard_normal(K))
    breaks = []
    for t in range(T):
        if t > INIT and rng.random() < break_rate:
            b = IC0 * unit(RHO * unit(b) + np.sqrt(1 - RHO ** 2) * unit(rng.standard_normal(K)))
            breaks.append(t)
        beta[t] = b
    x = rng.standard_normal((T, N, K))
    r = np.einsum("tnk,tk->tn", x, beta) + rng.standard_normal((T, N))   # r[t]为t+1日实现的收益
    xx = np.einsum("tnk,tnl->tkl", x, x)                                 # 每日的充分统计量
    xy = np.einsum("tnk,tn->tk", x, r)
    return {"x": x, "r": r, "beta": beta, "breaks": breaks,
            "cxx": np.concatenate([np.zeros((1, K, K)), xx.cumsum(0)]),
            "cxy": np.concatenate([np.zeros((1, K)), xy.cumsum(0)])}


def fit(d: dict, start: int, end: int) -> np.ndarray:
    """用第start..end-1日的特征及其对应收益做混合OLS（这些收益在end日收盘前均已实现）"""
    return np.linalg.solve(d["cxx"][end] - d["cxx"][start] + 1e-8 * np.eye(K), d["cxy"][end] - d["cxy"][start])


def daily_ic(d: dict, coef: np.ndarray, t: int) -> float:
    return float(np.corrcoef(d["x"][t] @ coef, d["r"][t])[0, 1])


class Cusum:
    """单侧CUSUM：监测标准化IC是否向下偏离基准水平"""

    def __init__(self, mean: float, std: float, h: float, k: float = 0.5):
        self.mean, self.std, self.h, self.k, self.s = mean, std, h, k, 0.0

    def update(self, ic: float) -> bool:
        self.s = max(0.0, self.s + (self.mean - ic) / self.std - self.k)
        return self.s > self.h


def experiment_a(seeds: range = range(200)) -> None:
    """模型在突变前估计好之后保持不变：前500日无突变（统计误报），随后发生突变（统计延迟）"""
    rules = {f"CUSUM h={h}": h for h in (3, 5, 8)}
    out = {name: {"false": 0, "delay": []} for name in list(rules) + ["60日均值<0"]}
    span = 500
    for seed in seeds:
        d = simulate(seed, break_rate=0.0)
        rng = np.random.default_rng(10_000 + seed)
        coef = fit(d, 0, INIT)
        base = np.array([daily_ic(d, coef, t) for t in range(INIT - 250, INIT)])    # 以最近250日的IC为基准
        tb = INIT + span                                                            # 突变时点
        unit = lambda v: v / np.linalg.norm(v)                                      # noqa: E731
        new = IC0 * unit(RHO * unit(d["beta"][0]) + np.sqrt(1 - RHO ** 2) * unit(rng.standard_normal(K)))
        r_new = d["x"][tb:tb + span] @ new + (d["r"][tb:tb + span] - d["x"][tb:tb + span] @ d["beta"][0])
        ic = np.array([daily_ic(d, coef, t) for t in range(INIT, tb)]
                      + [float(np.corrcoef(d["x"][tb + j] @ coef, r_new[j])[0, 1]) for j in range(span)])
        for name in out:
            if name.startswith("CUSUM"):
                det = Cusum(base.mean(), base.std(), rules[name])
                count, first_after = 0, None
                for j, v in enumerate(ic):
                    if j == span:
                        det.s = 0.0
                    if det.update(v):
                        if j < span:                                                # 突变前的报警为误报，复位后继续
                            count += 1
                            det.s = 0.0
                        elif first_after is None:
                            first_after = j - span
                out[name]["false"] += count
                out[name]["delay"].append(first_after if first_after is not None else span)
            else:
                roll = pd.Series(ic).rolling(60).mean().to_numpy()
                below = roll < 0
                pre = below[:span]
                out[name]["false"] += int(np.sum(pre[1:] & ~pre[:-1]) + pre[59])
                post = np.flatnonzero(below[span:])
                out[name]["delay"].append(int(post[0]) if len(post) else span)
    print(f"A. 监测规则（{len(seeds)}次重复；突变后模型的IC平均降至原来的约{RHO:.0%}）")
    print(f"   {'规则':14s}{'误报(次/年)':>10s}{'延迟中位数(日)':>12s}{'平均延迟':>8s}{'60日内发现%':>10s}")
    for name, v in out.items():
        delay = np.array(v["delay"])
        print(f"   {name:14s}{v['false'] / (len(seeds) * span / DAYS):10.2f}{np.median(delay):12.0f}"
              f"{delay.mean():8.0f}{100 * np.mean(delay <= 60):10.0f}")


def run_strategies(seed: int, save_path: bool = False) -> dict:
    d = simulate(seed)
    names = (["静态", "扩展窗口"] + [f"滚动{w}" for w in WINDOWS]
             + ["组合-等权", "组合-动态", "触发重训练", "已知突变点", "真实系数"])
    ic = {k: np.full(T, np.nan) for k in names}
    coefs: dict[str, np.ndarray] = {}
    static = fit(d, 0, INIT)
    trig_start, det, trig_coef, n_alarm = 0, None, static.copy(), 0
    recent = {f"滚动{w}": [] for w in WINDOWS}
    last_break = 0
    for t in range(INIT, T):
        if t in d["breaks"]:
            last_break = t
        if (t - INIT) % REFIT == 0:                                 # 常规重训练：只用t日之前已实现的数据
            coefs["扩展窗口"] = fit(d, 0, t)
            for w in WINDOWS:
                coefs[f"滚动{w}"] = fit(d, max(0, t - w), t)
            if t - trig_start >= 60:
                trig_coef = fit(d, trig_start, t)
            coefs["已知突变点"] = fit(d, last_break, t) if t - last_break >= 20 else coefs.get("已知突变点", static)
        if det is None and t - trig_start >= 250:                   # 用新模型最近250日的IC建立监测基准
            base = np.array([daily_ic(d, trig_coef, j) for j in range(t - 250, t)])
            det = Cusum(max(base.mean(), 0.01), base.std(), h=5)
        coefs["静态"], coefs["触发重训练"], coefs["真实系数"] = static, trig_coef, d["beta"][t]
        preds = {k: d["x"][t] @ coefs[k] for k in coefs}
        roll_names = list(recent)
        preds["组合-等权"] = np.mean([preds[k] / preds[k].std() for k in roll_names], axis=0)
        score = np.array([max(np.mean(recent[k][-60:]), 0.0) if len(recent[k]) >= 20 else 1.0 for k in roll_names])
        wgt = score / score.sum() if score.sum() > 0 else np.full(len(roll_names), 1 / len(roll_names))
        preds["组合-动态"] = sum(w_ * preds[k] / preds[k].std() for w_, k in zip(wgt, roll_names))
        for k in names:
            ic[k][t] = np.corrcoef(preds[k], d["r"][t])[0, 1]
        for k in roll_names:                                        # 当日IC在t+1日收盘后才可用于下一次加权
            recent[k].append(ic[k][t])
        if det is not None and det.update(ic["触发重训练"][t]):       # 报警：丢弃报警前的数据
            n_alarm += 1
            trig_start, det = t - 20, None                          # 保留报警前20日，近似突变发生的位置
            trig_coef = fit(d, max(0, t - 125), t + 1)              # 新数据不足时暂用最近125日过渡
    if save_path:
        roll = lambda v: pd.Series(v).rolling(120).mean().to_numpy()            # noqa: E731
        idx = np.arange(INIT + 120, T, 20)
        pd.DataFrame({"t": idx, "static": roll(ic["静态"])[idx], "roll250": roll(ic["滚动250"])[idx],
                      "trigger": roll(ic["触发重训练"])[idx]}).round(4).to_csv("ch8_model_decay_path.csv", index=False)
        print(f"   种子{seed}的突变时点: {d['breaks']}")
    return {"ic": {k: v[INIT:] for k, v in ic.items()}, "alarms": n_alarm, "breaks": len(d["breaks"])}


def experiment_b(seeds: range = range(30)) -> list[dict]:
    res = [run_strategies(s, save_path=(s == 0)) for s in seeds]
    print(f"\nB. 更新方式（{len(seeds)}个种子，每个{T - INIT}个样本外交易日；平均突变"
          f"{np.mean([r['breaks'] for r in res]):.1f}次，触发重训练平均报警{np.mean([r['alarms'] for r in res]):.1f}次）")
    print(f"   {'方法':12s}{'平均IC':>8s}{'占真实IC%':>9s}{'IC的IR(年化)':>12s}{'IC<0的年份%':>11s}")
    truth = np.mean([r["ic"]["真实系数"].mean() for r in res])
    for k in res[0]["ic"]:
        m = np.mean([r["ic"][k].mean() for r in res])
        ir = np.mean([r["ic"][k].mean() / r["ic"][k].std() * np.sqrt(DAYS) for r in res])
        yearly = np.concatenate([r["ic"][k][: (T - INIT) // DAYS * DAYS].reshape(-1, DAYS).mean(1) for r in res])
        print(f"   {k:12s}{m:8.4f}{100 * m / truth:9.0f}{ir:12.2f}{100 * np.mean(yearly < 0):11.1f}")
    return res


def max_drawdown(pnl: np.ndarray) -> float:
    c = np.cumsum(pnl)
    return float(np.max(np.maximum.accumulate(c) - c))


def experiment_c(res: list[dict]) -> None:
    """多空组合的日收益与当日IC成正比；仓位按此前60日平均IC相对目标水平缩放（上限1，下限0）"""
    print("\nC. 按近期IC缩放仓位：夏普比率 / 最大回撤（单位：日IC的累计值）/ 平均仓位")
    for k in ("静态", "滚动250", "触发重训练"):
        rows = []
        for r in res:
            ic = r["ic"][k]
            past = pd.Series(ic).rolling(60).mean().shift(1).to_numpy()            # 只用到上一日为止的IC
            scale = np.clip(np.nan_to_num(past, nan=IC0 / 2) / (IC0 / 2), 0, 1)
            pnl = ic * scale
            rows.append((ic.mean() / ic.std() * np.sqrt(DAYS), max_drawdown(ic),
                         pnl.mean() / pnl.std() * np.sqrt(DAYS), max_drawdown(pnl), scale.mean()))
        m = np.mean(rows, axis=0)
        print(f"   {k:10s} 满仓: {m[0]:5.2f} / {m[1]:5.2f}   缩放: {m[2]:5.2f} / {m[3]:5.2f}   平均仓位 {m[4]:.2f}")


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """群体稳定性指标：按训练样本的分位数分箱，比较两个样本在各箱中的占比"""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1]
    p = np.bincount(np.searchsorted(edges, expected), minlength=bins) / len(expected)
    q = np.bincount(np.searchsorted(edges, actual), minlength=bins) / len(actual)
    q = np.maximum(q, 1e-6)
    return float(np.sum((q - p) * np.log(q / p)))


def experiment_d() -> None:
    rng = np.random.default_rng(0)
    train = rng.standard_normal(100_000)
    print("\nD. PSI（训练样本为标准正态，10个等频分箱）")
    for name, live in (("同分布，样本量2500", rng.standard_normal(2500)),
                       ("同分布，样本量250", rng.standard_normal(250)),
                       ("均值偏移0.25", 0.25 + rng.standard_normal(2500)),
                       ("均值偏移0.5", 0.5 + rng.standard_normal(2500)),
                       ("标准差×1.5", 1.5 * rng.standard_normal(2500)),
                       ("标准差×2", 2.0 * rng.standard_normal(2500))):
        print(f"   {name:16s} PSI = {psi(train, live):.3f}")
    vals = [psi(train, rng.standard_normal(250)) for _ in range(500)]
    print(f"   同分布、样本量250时PSI的95%分位数 = {np.quantile(vals, 0.95):.3f}")


if __name__ == "__main__":
    experiment_a()
    results = experiment_b()
    experiment_c(results)
    experiment_d()
