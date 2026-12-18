"""
用途：第 7 章高频交易成本。
   本文件为最终版（LONG = replace(CFG, n_days=500)，5 个种子；cost_mult 只放大实际
   成本、阈值仍按基准成本；Sharpe 防零标准差；成本敏感性改为
   (h=12,always)/(h=12,band)/(h=48,band)；状态-常数成本对比改为 h=12 threshold）。
   依赖：ch7_fx_case_experiment.py（本目录 chap7_fx_case_dgp.py，
   须以该文件名放在同一目录或 Python 路径上），提供 CFG / simulate_market /
   trailing_mean。
设定：ALPHA=0.05（5 分钟 IC 约 0.05），PHI=0.95；每边显性费用 0.1 bp；
   每边滑点 = 0.05 x 当前 5 分钟波动；信号 x 为 AR(1)；sigma 为过去 4 小时
   RV 的 trailing mean；每 h 个窗口决策一次、持有 h 个窗口；前一半样本
   OLS 估计预测系数，后一半评价；规则 always / threshold / band（不交易区间）。
预期复现结果（实测，5 种子 x 500 天）：
   均 |pred|：5 分钟 0.14 bp、1 小时 1.25 bp、4 小时 2.28 bp；均往返成本 1.36 bp。
   5 分钟 always：CR>1 0.00，gross 0.132，net -0.003，Sharpe 10.04/-0.20，turnover 0.199。
   1 小时 always：0.36，1.216，0.785，7.71/4.96，0.636；
     threshold：0.729，0.459，7.18/4.52，0.394；
     band：0.874，0.741，5.52/4.68，0.195。
   4 小时 always：0.61，2.262，1.640，3.55/2.58，0.916；
     threshold：1.937，1.401，3.87/2.80，0.791；
     band：2.170，1.785，3.39/2.79，0.567。
   成本敏感性（净 Sharpe）：h=12 always 4.96->3.59->2.22；
     h=12 band 4.68->4.26->3.84；h=48 band 2.79->2.49->2.19。
   状态依赖 vs 常数成本（h=12 threshold）：4.52 -> 4.34。
   corr(单边成本，波动水平) = 0.665；单边成本分位数 10/50/90% = 0.551/0.669/0.82 bp。
   与本书  一致。
"""
from __future__ import annotations


"""
第7章 高频预测中的交易成本：成本阈值、不交易区间、预测周期与成本敏感性

沿用"外汇市场预测实战"的模拟市场（ch7_fx_case_experiment.simulate_market），
在其实现方差与相对价差之上加入一个弱可预测的收益成分：
    r_{t+1} = alpha * sigma_t * x_t + sqrt(RV_{t+1}) * eps_{t+1},
x_t 为可观测的持续信号（如订单流失衡），AR(1)，phi=0.95。
运行：python ch7_hf_cost_experiment.py
"""

import numpy as np

from dataclasses import replace

from ch7_fx_case_experiment import CFG, simulate_market, trailing_mean

LONG = replace(CFG, n_days=500)   # 约两年样本，保证长周期决策点足够多

ALPHA, PHI = 0.05, 0.95          # 5分钟信息系数约0.05；信号持续性
FEE = 0.1e-4                     # 每边显性费用0.1个基点
SLIP_K = 0.05                    # 每边滑点 = 0.05 * 当前5分钟波动
BINS_PER_YEAR = CFG.bins_per_day * 250


def make_returns(seed: int) -> dict[str, np.ndarray]:
    data = simulate_market(seed, LONG)
    rng = np.random.default_rng(1000 + seed)
    T = len(data["rv"])
    x = np.zeros(T)
    e = rng.normal(scale=np.sqrt(1 - PHI ** 2), size=T)
    for t in range(1, T):
        x[t] = PHI * x[t - 1] + e[t]
    sigma = np.sqrt(trailing_mean(data["rv"], 48))          # 过去4小时的波动水平（t时已知）
    r = np.full(T, np.nan)
    r[1:] = ALPHA * sigma[:-1] * x[:-1] + np.sqrt(data["rv"][1:]) * rng.normal(size=T - 1)
    one_side = data["spread"] / 2 + FEE + SLIP_K * sigma     # 单边成本：半价差+费用+滑点
    return {"r": r, "x": x, "sigma": sigma, "one_side": one_side, "spread": data["spread"]}


def backtest(d: dict, h: int, rule: str, cost_mult: float = 1.0, cost_est: str = "state") -> dict:
    """每 h 个窗口决策一次、持有 h 个窗口；前一半样本估计预测系数，后一半评价。
    cost_mult 只放大实际发生的成本，交易阈值仍按基准成本估计（信号不变，检验成本敏感性）"""
    T = len(d["r"])
    decide = np.arange(48, T - h, h)
    fwd = np.array([d["r"][t + 1:t + h + 1].sum() for t in decide])       # 持有期对数收益
    z = d["sigma"][decide] * d["x"][decide] * (1 - PHI ** h) / (1 - PHI)  # 预测变量
    half = len(decide) // 2
    beta = (z[:half] @ fwd[:half]) / (z[:half] @ z[:half])                # 训练期OLS
    pred, fwd = beta * z[half:], fwd[half:]
    side_base = d["one_side"][decide[half:]]
    side = cost_mult * side_base                                          # 实际成本
    if cost_est == "constant":                                            # 用训练期平均成本代替当前成本
        side_est = np.full_like(side_base, d["one_side"][decide[:half]].mean())
    else:
        side_est = side_base
    round_trip = 2 * side_est
    w = np.zeros(len(pred)); prev = 0.0
    for i, p in enumerate(pred):
        if rule == "always":
            prev = np.sign(p)
        elif rule == "threshold":                                        # |r_hat| > 往返成本才持仓
            prev = np.sign(p) if abs(p) > round_trip[i] else 0.0
        elif rule == "band":                                              # 不交易区间：弱信号时保持原仓位
            if abs(p) > round_trip[i]:
                prev = np.sign(p)
        w[i] = prev
    dw = np.abs(np.diff(np.r_[0.0, w]))
    gross = w * fwd
    net = gross - side * dw
    per_year = BINS_PER_YEAR / h
    ic = np.corrcoef(pred, fwd)[0, 1]
    sr = lambda v: v.mean() / v.std() * np.sqrt(per_year) if v.std() > 0 else 0.0
    return {"IC": ic, "gross_bp": 1e4 * gross.mean(), "net_bp": 1e4 * net.mean(),
            "sharpe_gross": sr(gross), "sharpe_net": sr(net),
            "turnover": dw.mean(), "in_market": np.mean(w != 0),
            "cr_gt1": np.mean(np.abs(pred) > 2 * side),                     # 成本覆盖比 CR>1 的比例
            "pred_bp": 1e4 * np.mean(np.abs(pred)), "cost_rt_bp": 1e4 * np.mean(2 * side)}


def main(seeds=range(5)) -> None:
    D = [make_returns(s) for s in seeds]
    avg = lambda rows, k: np.mean([r[k] for r in rows])
    print("h  rule        IC     |r_hat|bp  RTcost bp  CR>1   gross bp  net bp  SR_gross SR_net  turnover  in_mkt")
    for h in (1, 12, 48):
        for rule in ("always", "threshold", "band"):
            rows = [backtest(d, h, rule) for d in D]
            print(f"{h:<3}{rule:<11}{avg(rows,'IC'):6.3f}{avg(rows,'pred_bp'):10.2f}{avg(rows,'cost_rt_bp'):10.2f}"
                  f"{avg(rows,'cr_gt1'):7.2f}{avg(rows,'gross_bp'):10.3f}{avg(rows,'net_bp'):8.3f}"
                  f"{avg(rows,'sharpe_gross'):8.2f}{avg(rows,'sharpe_net'):8.2f}{avg(rows,'turnover'):9.3f}{avg(rows,'in_market'):8.2f}")
    print("\n成本敏感性（信号与阈值不变，实际成本放大；净夏普比率）")
    for h, rule in ((12, "always"), (12, "band"), (48, "band")):
        txt = []
        for m in (1.0, 1.5, 2.0):
            rows = [backtest(d, h, rule, cost_mult=m) for d in D]
            txt.append(f"x{m}: {avg(rows,'sharpe_net'):.2f}")
        print(f"  h={h} {rule:<7}", "  ".join(txt))
    print("\n状态依赖成本 vs 常数成本估计（h=12，threshold规则）")
    for est in ("state", "constant"):
        rows = [backtest(d, 12, "threshold", cost_est=est) for d in D]
        print(f"  {est:<9} SR_net {avg(rows,'sharpe_net'):.2f} net bp {avg(rows,'net_bp'):.3f} in_mkt {avg(rows,'in_market'):.2f}")
    c = np.concatenate([d["one_side"][48:] for d in D]); s = np.concatenate([d["sigma"][48:] for d in D])
    ok = ~np.isnan(c) & ~np.isnan(s)
    print("\ncorr(单边成本, 波动水平) = %.3f" % np.corrcoef(c[ok], s[ok])[0, 1])
    print("单边成本分位数(bp) 10/50/90%%: %s" % np.round(1e4 * np.quantile(c[ok], [0.1, 0.5, 0.9]), 3))


if __name__ == "__main__":
    main()
