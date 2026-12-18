"""
第8章 交易成本与策略稳定性：在"配对交易实战"的回测引擎上做稳健性检验（模拟数据）

依赖同目录下的 ch8_pairs_case_experiment.py（资产池模拟、配对筛选、逐对交易与滚动回测）。
基准设定：检验作门槛、按相关系数排序，z_open=2.0，其余同案例；20个随机种子的测试期。
  A. 成本情景：成本率乘以0至6倍，以及融券费率对净收益的拖累；
  B. 参数扰动：开仓阈值×形成期长度的网格，以及平仓阈值、最长持有期的单项扰动；
  C. 时间稳定性：逐年净收益；
  D. 关系稳定性：各交易期的配对命中率与当期收益的关系，以及上一期止损比例对下一期的预示作用。
运行：python ch8_pairs_robustness_experiment.py   （约4分钟）
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ch8_pairs_case_experiment import DAYS, Config, performance, simulate_universe, walk_forward

SEEDS = range(20)
BASE = replace(Config(), rank_by="corr", z_open=2.0)


def test_run(cfg: Config, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    uni = simulate_universe(cfg, seed)
    return walk_forward(cfg, uni, cfg.dev_years * DAYS, cfg.years * DAYS)


def mean_metrics(cfg: Config) -> dict[str, float]:
    rows = []
    for seed in SEEDS:
        daily, ledger, _ = test_run(cfg, seed)
        m = performance(daily["net"].to_numpy())
        rows.append({"sharpe": m["sharpe"], "ret": m["ann_ret"], "mdd": m["mdd"],
                     "trades": len(ledger) / (len(daily) / DAYS)})
    return pd.DataFrame(rows).mean().to_dict()


def experiment_a() -> None:
    print("A. 成本情景（成本率倍数 -> 净夏普 / 年化净收益% / 年交易笔数）")
    for scale in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
        m = mean_metrics(replace(BASE, cost_scale=scale))
        print(f"   x{scale:<4.1f} {m['sharpe']:6.2f} {100 * m['ret']:7.2f} {m['trades']:7.1f}")
    exposure, unit = [], []
    for seed in SEEDS:
        daily, ledger, _ = test_run(BASE, seed)
        exposure.append(ledger["days"].sum() / (BASE.n_pairs * len(daily)))
        unit.append((ledger["cost"] / 2).mean())
    print(f"   平均持仓比例（占承诺资金） {np.mean(exposure):.2f}；单次开仓或平仓的平均成本 {1e4 * np.mean(unit):.1f}个基点")
    for fee in (0.01, 0.03, 0.05):
        print(f"   融券年费率{fee:.0%}: 年化拖累约 {100 * fee * 0.5 * np.mean(exposure):.2f}%（空头约占持仓敞口的一半）")


def experiment_b() -> None:
    print("\nB. 参数网格：净夏普（行=形成期，列=开仓阈值）")
    grid_z = (1.0, 1.5, 2.0, 2.5, 3.0)
    print("        " + "".join(f"{z:>7.1f}" for z in grid_z))
    for formation in (126, 252, 504):
        row = [mean_metrics(replace(BASE, formation=formation, z_open=z))["sharpe"] for z in grid_z]
        print(f"   {formation:4d} " + "".join(f"{v:7.2f}" for v in row))
    print("   单项扰动（净夏普 / 最大回撤%）")
    for name, change in {"z_close=0.0": {"z_close": 0.0}, "z_close=1.0": {"z_close": 1.0},
                         "最长持有20日": {"max_hold": 20}, "最长持有120日": {"max_hold": 120},
                         "止损z=3": {"z_stop": 3.0}, "止损z=5": {"z_stop": 5.0},
                         "交易期63日": {"trading": 63}, "每期5对": {"n_pairs": 5}, "每期15对": {"n_pairs": 15}}.items():
        m = mean_metrics(replace(BASE, **change))
        print(f"   {name:12s} {m['sharpe']:6.2f} {100 * m['mdd']:6.2f}")


def experiment_c() -> None:
    print("\nC. 逐年净收益(%)：种子0，以及20个种子中年度收益为正的比例")
    yearly = []
    for seed in SEEDS:
        daily, _, _ = test_run(BASE, seed)
        y = daily["net"].groupby(np.arange(len(daily)) // DAYS).sum()
        yearly.append(y.to_numpy())
        if seed == 0:
            print("   种子0:", np.round(100 * y.to_numpy(), 2))
    yearly = np.array(yearly)
    print(f"   年度收益为正的比例 {np.mean(yearly > 0):.2f}；最差年度(各种子平均) {100 * yearly.min(1).mean():.2f}%；"
          f"最好年度 {100 * yearly.max(1).mean():.2f}%")


def experiment_d() -> None:
    rows = []
    for seed in SEEDS:
        uni = simulate_universe(BASE, seed)
        prev_stop = np.nan
        for start in range(BASE.dev_years * DAYS, BASE.years * DAYS - BASE.trading + 1, BASE.trading):
            daily, ledger, hit = walk_forward(BASE, uni, start, start + BASE.trading)
            stop_share = float(np.mean(ledger["reason"].isin(["止损", "到期"]))) if len(ledger) else 0.0
            rows.append({"hit": hit, "ret": daily["net"].sum(), "prev_stop": prev_stop, "stop": stop_share})
            prev_stop = stop_share
    df = pd.DataFrame(rows)
    print(f"\nD. 交易期层面（{len(df)}个交易期）：命中率与当期净收益的相关系数 {df['hit'].corr(df['ret']):.2f}")
    bins = pd.cut(df["hit"], [-0.01, 0.4, 0.7, 1.0], labels=["命中率<=0.4", "0.4-0.7", ">0.7"])
    g = df.groupby(bins, observed=True)["ret"].agg(["size", "mean", lambda v: np.mean(v > 0)])
    g.columns = ["期数", "平均净收益", "为正比例"]
    g["平均净收益"] *= 100
    print(g.round(2).to_string())
    print(f"   当期止损/到期比例与当期净收益的相关系数 {df['stop'].corr(df['ret']):.2f}")
    d2 = df.dropna()
    print(f"   上一期止损/到期比例与下一期净收益的相关系数 {d2['prev_stop'].corr(d2['ret']):.2f}")
    hi = d2["prev_stop"] > d2["prev_stop"].median()
    print(f"   上一期该比例高于中位数时，下一期平均净收益 {100 * d2.loc[hi, 'ret'].mean():.2f}%；"
          f"低于中位数时 {100 * d2.loc[~hi, 'ret'].mean():.2f}%")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
    experiment_d()
