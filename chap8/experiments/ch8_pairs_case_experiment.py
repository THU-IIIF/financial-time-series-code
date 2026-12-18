"""
第8章 配对交易实战：从资产池到交易记录的完整样本外流程（模拟数据）

资产池：30个资产、5个行业，其中10对资产存在协整关系；每对关系每年以15%的概率破裂（价差变为随机游走），
破裂后每年以30%的概率在新的价差水平上恢复；
其余资产只共享行业趋势。全部12年数据划分为开发期（前5年）与测试期（后7年）。

流程：
  1. 形成期（过去252日）：只在同一行业内配对 -> 收益相关系数初筛 -> 半衰期过滤
     -> 按协整检验统计量排序，或以检验为门槛按相关系数排序，取前K对，并估计对冲系数与价差的均值、标准差；
  2. 交易期（随后126日）：参数固定，按阈值规则交易（含止损与最长持有期），
     t日收盘形成的仓位在t+1日获得收益，两条腿按各自的成本率计费，期末平仓；
  3. 排序方式与开仓阈值（共6种设定）在开发期内用同样的滚动流程选择，测试期只运行一次；
  4. 保存逐笔交易记录，输出毛/净绩效、按退出原因与开仓偏离的分组、分市场阶段表现、
     对市场收益的回归，以及多随机种子与参数敏感性检验。
运行：python ch8_pairs_case_experiment.py   （约1分钟；生成 pairs_case_trades.csv 与 pairs_case_nav.csv）
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

DAYS = 252


@dataclass(frozen=True)
class Config:
    years: int = 12
    dev_years: int = 5                 # 开发期：前5年（含第1年的初始形成期）
    n_sectors: int = 5
    per_sector: int = 6
    formation: int = 252
    trading: int = 126
    n_pairs: int = 10
    prescreen: int = 30                # 相关系数初筛保留的配对数
    hl_min: float = 2.0                # 半衰期过滤区间（交易日）
    hl_max: float = 40.0
    z_open: float = 2.0
    z_close: float = 0.5
    z_stop: float = 4.0
    max_hold: int = 60
    cost_scale: float = 1.0            # 成本率的缩放系数，用于敏感性分析
    rank_by: str = "df_t"              # 最终排序依据："df_t"（检验统计量）或"corr"（相关系数）
    df_gate: float = -2.0              # rank_by="corr"时，协整检验统计量须低于此门槛
    same_sector: bool = True           # 是否只在同一行业内配对


@dataclass(frozen=True)
class Universe:
    log_price: np.ndarray              # T × N
    sector: np.ndarray                 # 每个资产所属行业
    cost: np.ndarray                   # 每个资产的单边成本率
    true_pairs: dict[tuple[int, int], np.ndarray]   # 真实配对 -> 每日是否处于协整状态


# ---------------------------------------------------------------- 数据生成
def simulate_universe(cfg: Config, seed: int) -> Universe:
    rng = np.random.default_rng(seed)
    t_len, n = cfg.years * DAYS, cfg.n_sectors * cfg.per_sector
    market = np.cumsum(2e-4 + 0.008 * rng.standard_normal(t_len))
    p = np.empty((t_len, n))
    true_pairs: dict[tuple[int, int], np.ndarray] = {}
    p_break, p_recover = 1 - 0.85 ** (1 / DAYS), 1 - 0.70 ** (1 / DAYS)   # 年破裂概率15%、年恢复概率30%
    for s in range(cfg.n_sectors):
        sector_trend = market + np.cumsum(0.008 * rng.standard_normal(t_len))
        base = s * cfg.per_sector
        for k in range(2):                                     # 每个行业两对协整资产
            trend = sector_trend + np.cumsum(0.006 * rng.standard_normal(t_len))
            beta = rng.uniform(0.8, 1.25)
            u, e = np.zeros(t_len), 0.005 * rng.standard_normal(t_len)
            intact, level, flip = np.ones(t_len, dtype=bool), 0.0, rng.random(t_len)
            for t in range(1, t_len):
                intact[t] = (flip[t] >= p_break) if intact[t - 1] else (flip[t] < p_recover)
                if intact[t] and not intact[t - 1]:
                    level = u[t - 1]                           # 关系恢复时在新的水平上建立均衡
                u[t] = (level + 0.95 * (u[t - 1] - level) if intact[t] else u[t - 1]) + e[t]
            a, b = base + 2 * k, base + 2 * k + 1
            p[:, a], p[:, b] = trend + 0.5 * u, beta * trend - 0.5 * u
            true_pairs[(a, b)] = intact
        for k in range(4, cfg.per_sector):                     # 只共享行业趋势的资产
            p[:, base + k] = sector_trend + np.cumsum(0.007 * rng.standard_normal(t_len))
    cost = rng.uniform(3e-4, 1e-3, n)                          # 单边3至10个基点，因资产而异
    return Universe(p, np.repeat(np.arange(cfg.n_sectors), cfg.per_sector), cost, true_pairs)


# ---------------------------------------------------------------- 形成期：筛选与估计
def select_pairs(cfg: Config, uni: Universe, start: int) -> pd.DataFrame:
    """只使用[start-formation, start)的数据，返回选中的配对及其参数"""
    pf = uni.log_price[start - cfg.formation:start]
    ii, jj = np.triu_indices(pf.shape[1], k=1)
    if cfg.same_sector:                                        # 经济先验：同一行业
        same = uni.sector[ii] == uni.sector[jj]
        ii, jj = ii[same], jj[same]
    x, y = pf[:, jj], pf[:, ii]
    xm, ym = x.mean(0), y.mean(0)
    beta = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    alpha = ym - beta * xm
    u = y - alpha - beta * x
    lag, du = u[:-1], np.diff(u, axis=0)
    rho = (lag * du).sum(0) / (lag ** 2).sum(0)                # Δu = rho·u_{t-1} + e
    se = np.sqrt(((du - rho * lag) ** 2).sum(0) / (len(du) - 1) / (lag ** 2).sum(0))
    phi = 1 + rho
    half_life = np.where((phi > 0) & (phi < 1), np.log(2) / -np.log(np.clip(phi, 1e-9, 1 - 1e-9)), np.inf)
    corr = np.corrcoef(np.diff(pf, axis=0).T)[ii, jj]
    table = pd.DataFrame({"i": ii, "j": jj, "alpha": alpha, "beta": beta, "sd": u.std(0, ddof=2),
                          "df_t": rho / se, "half_life": half_life, "corr": corr})
    table = table[table["half_life"].between(cfg.hl_min, cfg.hl_max) & (table["beta"] > 0)]
    if cfg.rank_by == "corr":                                  # 检验只作门槛，按相关系数排序
        table = table[table["df_t"] < cfg.df_gate].nlargest(cfg.n_pairs, "corr")
    else:                                                      # 相关系数初筛后按检验统计量排序
        table = table.nlargest(cfg.prescreen, "corr").nsmallest(cfg.n_pairs, "df_t")
    return table.reset_index(drop=True)


# ---------------------------------------------------------------- 交易期：逐对交易并记录
def trade_pair(cfg: Config, uni: Universe, pair: pd.Series, start: int, end: int
               ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """在[start, end)内交易一个配对；返回逐日毛收益、逐日成本与逐笔交易记录"""
    i, j, beta = int(pair["i"]), int(pair["j"]), float(pair["beta"])
    p = uni.log_price
    z = (p[start - 1:end, i] - pair["alpha"] - beta * p[start - 1:end, j]) / pair["sd"]
    spread_ret = (np.diff(p[start - 1:end, i]) - beta * np.diff(p[start - 1:end, j])) / (1 + abs(beta))
    unit_cost = cfg.cost_scale * (uni.cost[i] + abs(beta) * uni.cost[j]) / (1 + abs(beta))
    n = end - start
    gross, cost = np.zeros(n), np.zeros(n)
    trades: list[dict] = []
    state, held, locked, open_trade = 0.0, 0, False, None
    for t in range(n):                                         # z[t]为第start-1+t日收盘时的信号
        zt, reason = z[t], None
        if locked and abs(zt) < cfg.z_close:
            locked = False
        if state != 0:
            if abs(zt) < cfg.z_close:
                reason = "回归"
            elif abs(zt) > cfg.z_stop:
                reason, locked = "止损", True
            elif held >= cfg.max_hold:
                reason, locked = "到期", True
            elif t == n - 1:
                reason = "期末"
        new = 0.0 if reason else state
        if state == 0 and not locked and cfg.z_open < abs(zt) < cfg.z_stop and t < n - 1:
            new = -float(np.sign(zt))
        change = abs(new - state)
        if reason:                                             # 平仓
            cost[t] += unit_cost
            open_trade.update(exit_day=start - 1 + t, exit_z=zt, reason=reason, days=held)
            open_trade["cost"] += unit_cost
            trades.append(open_trade)
            open_trade = None
        elif change:                                           # 开仓
            cost[t] += unit_cost
            open_trade = {"i": i, "j": j, "entry_day": start - 1 + t, "entry_z": zt, "side": new,
                          "gross": 0.0, "cost": unit_cost}
        state = new
        held = held + 1 if state != 0 else 0
        gross[t] = state * spread_ret[t]                       # 第start+t日实现的收益
        if open_trade is not None:
            open_trade["gross"] += gross[t]
    return gross, cost, trades


def walk_forward(cfg: Config, uni: Universe, first: int, last: int) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """在[first, last)内滚动运行；返回逐日组合收益（承诺资金口径）、交易记录与配对命中率"""
    daily, ledger, hits = [], [], []
    for start in range(first, last - cfg.trading + 1, cfg.trading):
        end = start + cfg.trading
        pairs = select_pairs(cfg, uni, start)
        g, c = np.zeros(cfg.trading), np.zeros(cfg.trading)
        for _, pair in pairs.iterrows():
            gi, ci, trades = trade_pair(cfg, uni, pair, start, end)
            g, c = g + gi / cfg.n_pairs, c + ci / cfg.n_pairs
            key = (int(pair["i"]), int(pair["j"]))
            intact = key in uni.true_pairs and bool(uni.true_pairs[key][start:end].all())
            hits.append(intact)
            for tr in trades:
                tr.update(period_start=start, true_pair=key in uni.true_pairs, intact=intact,
                          net=tr["gross"] - tr["cost"])
            ledger.extend(trades)
        daily.append(pd.DataFrame({"day": np.arange(start, end), "gross": g, "cost": c}))
    out = pd.concat(daily, ignore_index=True)
    out["net"] = out["gross"] - out["cost"]
    return out, pd.DataFrame(ledger), float(np.mean(hits)) if hits else float("nan")


# ---------------------------------------------------------------- 绩效评价
def performance(ret: np.ndarray) -> dict[str, float]:
    years = len(ret) / DAYS
    mu, sd = ret.mean() * DAYS, ret.std(ddof=1) * np.sqrt(DAYS)
    sharpe = mu / sd if sd > 0 else 0.0
    wealth = np.cumsum(ret)
    return {"ann_ret": mu, "ann_vol": sd, "sharpe": sharpe,
            "sharpe_se": float(np.sqrt((1 + 0.5 * sharpe ** 2) / years)),
            "mdd": float(np.max(np.maximum.accumulate(wealth) - wealth))}


def choose_config(cfg: Config, uni: Universe) -> tuple[Config, dict[tuple[str, float], float]]:
    """开发期内用同样的滚动流程比较6种设定（2种排序方式×3个开仓阈值）的净夏普比率"""
    first, last = cfg.formation, cfg.dev_years * DAYS
    scores = {}
    for rank_by in ("df_t", "corr"):
        for z in (1.5, 2.0, 2.5):
            trial = replace(cfg, rank_by=rank_by, z_open=z)
            scores[(rank_by, z)] = performance(walk_forward(trial, uni, first, last)[0]["net"].to_numpy())["sharpe"]
    rank_by, z = max(scores, key=scores.get)
    return replace(cfg, rank_by=rank_by, z_open=z), scores


def run_case(cfg: Config, seed: int) -> dict:
    uni = simulate_universe(cfg, seed)
    cfg, dev_scores = choose_config(cfg, uni)
    daily, ledger, hit = walk_forward(cfg, uni, cfg.dev_years * DAYS, cfg.years * DAYS)
    market = np.diff(uni.log_price.mean(axis=1))[daily["day"].to_numpy() - 1]
    return {"cfg": cfg, "uni": uni, "daily": daily, "ledger": ledger, "hit": hit,
            "dev_scores": dev_scores, "market": market}


def report(case: dict) -> None:
    daily, ledger, market = case["daily"], case["ledger"], case["market"]
    print("开发期净夏普（排序方式, 阈值）:", {k: round(float(v), 2) for k, v in case["dev_scores"].items()})
    print(f"选定: rank_by = {case['cfg'].rank_by}, z_open = {case['cfg'].z_open}")
    print(f"测试期 {len(daily)} 个交易日，{len(ledger)} 笔交易，配对命中率 {case['hit']:.2f}")
    for name in ("gross", "net"):
        m = performance(daily[name].to_numpy())
        print(f"  {name:5s} 年化收益 {100 * m['ann_ret']:.2f}%  波动 {100 * m['ann_vol']:.2f}%  夏普 {m['sharpe']:.2f}"
              f" (标准误 {m['sharpe_se']:.2f})  最大回撤 {100 * m['mdd']:.2f}%")
    years = len(daily) / DAYS
    print(f"  年化成本 {100 * daily['cost'].sum() / years:.2f}%  年交易笔数 {len(ledger) / years:.1f}"
          f"  平均持有 {ledger['days'].mean():.1f}日  胜率 {np.mean(ledger['net'] > 0):.2f}")

    def group(by: pd.Series, title: str) -> None:
        g = ledger.groupby(by, observed=True).agg(笔数=("net", "size"), 平均净收益=("net", "mean"),
                                                  胜率=("net", lambda v: np.mean(v > 0)), 平均持有=("days", "mean"),
                                                  净收益合计=("net", "sum"))
        g["平均净收益"] *= 100
        g["净收益合计"] *= 100
        print(f"\n{title}（单笔收益按该配对总敞口计，%）\n{g.round(2).to_string()}")

    group(ledger["reason"], "按退出原因")
    excess = ledger["entry_z"].abs() - case["cfg"].z_open
    group(pd.cut(excess, [-1, 0.2, 0.5, 10], labels=["超出<0.2", "0.2-0.5", ">0.5"]), "按开仓时|z|超出阈值的幅度")
    group(ledger["intact"].map({True: "交易期内真实协整", False: "其他"}), "按配对的真实状态")

    net = daily["net"].to_numpy()
    vol = pd.Series(market).rolling(63).std().shift(1).to_numpy()
    trend = pd.Series(market).rolling(126).sum().shift(1).to_numpy()
    print("\n分市场阶段（阶段由此前的市场收益划分）")
    for label, mask in (("高波动", vol > np.nanmedian(vol)), ("低波动", vol <= np.nanmedian(vol)),
                        ("此前半年上涨", trend > 0), ("此前半年下跌", trend <= 0)):
        m = performance(net[mask])
        print(f"  {label:8s} 天数 {mask.sum():5d}  年化净收益 {100 * m['ann_ret']:.2f}%  夏普 {m['sharpe']:.2f}")
    slope = np.cov(net, market)[0, 1] / market.var(ddof=1)
    resid = net - net.mean() - slope * (market - market.mean())
    alpha = net.mean() - slope * market.mean()
    print(f"对市场收益回归: beta = {slope:.3f}, 年化alpha = {100 * alpha * DAYS:.2f}%, "
          f"t = {alpha / (resid.std(ddof=2) / np.sqrt(len(net))):.2f}")
    half = len(net) // 2
    print(f"前半段夏普 {performance(net[:half])['sharpe']:.2f}，后半段夏普 {performance(net[half:])['sharpe']:.2f}")


def main() -> None:
    cfg = Config()
    case = run_case(cfg, seed=0)
    report(case)
    case["ledger"].to_csv("pairs_case_trades.csv", index=False)
    nav = case["daily"].assign(cum_gross=lambda d: d["gross"].cumsum(), cum_net=lambda d: d["net"].cumsum())
    nav.to_csv("pairs_case_nav.csv", index=False)

    print("\n稳健性：50个随机种子（每个种子独立地在开发期选阈值、在测试期运行一次）")
    rows = []
    for seed in range(50):
        c = run_case(cfg, seed)
        d = c["daily"]
        rows.append({"gross": performance(d["gross"].to_numpy())["sharpe"],
                     "net": performance(d["net"].to_numpy())["sharpe"],
                     "ret": d["net"].mean() * DAYS, "hit": c["hit"],
                     "choice": f"{c['cfg'].rank_by}/{c['cfg'].z_open}",
                     "dev": max(c["dev_scores"].values())})
    df = pd.DataFrame(rows)
    print(f"  毛夏普 {df['gross'].mean():.2f}  净夏普 {df['net'].mean():.2f} (种子间标准差 {df['net'].std():.2f})"
          f"  净夏普>0的比例 {np.mean(df['net'] > 0):.2f}  年化净收益 {100 * df['ret'].mean():.2f}%"
          f"  命中率 {df['hit'].mean():.2f}")
    print(f"  选中的设定分布: {df['choice'].value_counts().sort_index().to_dict()}")
    print(f"  被选中设定的开发期净夏普均值 {df['dev'].mean():.2f} -> 测试期 {df['net'].mean():.2f}")

    base = replace(cfg, rank_by="corr", z_open=2.0)
    print("\n敏感性（种子0-19的测试期净夏普均值；设定固定为相关系数排序、z_open=2，不再选择）")
    variants = {"基准": {}, "z_open=1.5": {"z_open": 1.5}, "z_open=2.5": {"z_open": 2.5},
                "按检验统计量排序": {"rank_by": "df_t"}, "不设协整检验门槛": {"df_gate": 1e9},
                "不限同一行业": {"same_sector": False},
                "成本加倍": {"cost_scale": 2.0}, "无止损与持有期限制": {"z_stop": 1e9, "max_hold": 10 ** 9},
                "不做半衰期过滤": {"hl_min": 0.0, "hl_max": 1e9}}
    for name, change in variants.items():
        c2 = replace(base, **change)
        vals = []
        for seed in range(20):
            uni = simulate_universe(c2, seed)
            d = walk_forward(c2, uni, c2.dev_years * DAYS, c2.years * DAYS)[0]
            vals.append((performance(d["net"].to_numpy())["sharpe"], performance(d["net"].to_numpy())["mdd"]))
        v = np.mean(vals, axis=0)
        print(f"  {name:18s} 净夏普 {v[0]:.2f}  最大回撤 {100 * v[1]:.2f}%")


if __name__ == "__main__":
    main()
