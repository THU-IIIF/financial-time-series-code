"""
第8章 一个完整的量化预测系统案例（模拟数据）

数据层 -> 预测层 -> 信号与组合层 -> 执行层 -> 评价层 -> 监测与风险层，全部按时间顺序运行。
  市场：N只股票（含上市、退市与停牌），收益 = 市场因子 + 可预测的特质部分 + 噪声；
        可预测部分来自慢变量（质量）与短期反转（在低流动性股票中更强），反转效应在
        BREAK_DAY之后减弱，用来检验监测模块。
  时点：t日收盘后形成特征与预测；t+1日收盘成交；持仓获得t+2日的收益。预测目标与此对齐。
  划分：训练期 | 验证期（选择模型设定与调仓速度）| 测试期（只运行一次）。
依赖同目录下的 ch8_var_experiment.py、ch8_risk_backtest_experiment.py、ch8_model_decay_experiment.py。
运行：python ch8_system_case_experiment.py   （约1分钟；生成 ch8_system_case_log.csv）
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from ch8_model_decay_experiment import Cusum
from ch8_risk_backtest_experiment import lr_ind, lr_uc
from ch8_var_experiment import ewma_vol

DAYS = 252
FEATURES = ("rev5", "mom60", "vol20", "liq", "quality", "rev5*liq")


@dataclass(frozen=True)
class Config:
    n_stocks: int = 300
    n_days: int = 3024                 # 12年
    train_end: int = 756               # 前3年：初始训练期
    valid_end: int = 1260              # 第4、5年：验证期；其后为测试期
    break_day: int = 2100              # 反转效应减弱的时点（研究者不知道）
    window: int = 500                  # 训练窗口（交易日）
    ridge: float = 100.0               # 岭回归的惩罚系数
    interaction: bool = True           # 是否加入 rev5*liq 交互项
    refit: int = 21                    # 重训练间隔
    top_frac: float = 0.2              # 持有预测值最高的比例
    kappa: float = 1.0                 # 调仓速度
    cost: float = 0.0010               # 比例成本（单边，含税费与价差）
    impact: float = 1.0                # 平方根冲击系数
    capital: float = 1e8               # 资金规模（元）
    lag: int = 2                       # 特征日到收益实现日的间隔（t日信号 -> t+2日收益）


@dataclass
class Market:
    ret: np.ndarray                    # (T, N) 日收益率，ret[t]为t-1日收盘到t日收盘
    alive: np.ndarray                  # (T, N) 是否已上市且未退市
    tradable: np.ndarray               # (T, N) 是否可交易（未停牌）
    adv: np.ndarray                    # (N,) 日均成交额
    quality: np.ndarray                # (T, N) 带噪声观测的慢变量


@dataclass
class RunResult:
    log: pd.DataFrame                  # 逐日运行记录
    weights: np.ndarray                # 最后一日的持仓
    versions: int                      # 模型版本数


# ------------------------------------------------------------------ 数据层
def simulate_market(cfg: Config, seed: int) -> Market:
    rng = np.random.default_rng(seed)
    t_, n = cfg.n_days, cfg.n_stocks
    state = np.zeros(t_, dtype=bool)                               # 市场的高波动状态
    for t in range(1, t_):
        state[t] = rng.random() < ((1 - 1 / 40) if state[t - 1] else 1 / 250)
    market = 0.0003 + np.where(state, 0.020, 0.008) * rng.standard_normal(t_)
    beta = rng.normal(1.0, 0.3, n)
    sigma = np.exp(rng.normal(np.log(0.018), 0.3, n))
    liq = rng.standard_normal(n)                                   # 流动性（标准化的对数成交额）
    adv = np.exp(np.log(2e8) + 1.0 * liq)
    q = np.empty((t_, n))
    q[0] = rng.standard_normal(n)
    for t in range(1, t_):
        q[t] = 0.98 * q[t - 1] + np.sqrt(1 - 0.98 ** 2) * rng.standard_normal(n)
    eps = rng.standard_normal((t_, n))
    ret = np.empty((t_, n))
    ret[0] = beta * market[0] + sigma * eps[0]
    csum = np.concatenate([np.zeros((1, n)), eps.cumsum(0)])
    for t in range(1, t_):
        rev = -(csum[t] - csum[max(0, t - 5)]) / np.sqrt(5)        # 过去5日特质收益的反向
        b_rev = 0.030 if t < cfg.break_day else 0.008
        alpha = 0.020 * q[t - 1] + b_rev * rev * (1 - 0.5 * liq)
        ret[t] = beta * market[t] + sigma * (alpha + eps[t])
    start = np.where(rng.random(n) < 0.15, rng.integers(0, t_ - 500, n), 0)       # 15%的股票期间上市
    end = np.where(rng.random(n) < 0.12, rng.integers(400, t_, n), t_)            # 12%的股票期间退市
    end = np.maximum(end, start + 300)
    days = np.arange(t_)[:, None]
    alive = (days >= start) & (days < end)
    for i in np.flatnonzero(end < t_):                              # 退市前最后一日的收益为-30%
        ret[end[i] - 1, i] = -0.30
    tradable = alive & (rng.random((t_, n)) > 0.01)                 # 每日约1%的股票停牌
    quality = q + 0.5 * rng.standard_normal((t_, n))
    return Market(ret=np.where(alive, ret, 0.0), alive=alive, tradable=tradable, adv=adv, quality=quality)


def zscore(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """横截面标准化（只用mask内的股票），并在正负3处缩尾；mask外为0"""
    out = np.zeros_like(x)
    for t in range(len(x)):
        m = mask[t]
        if m.sum() > 10:
            v = x[t, m]
            out[t, m] = np.clip((v - v.mean()) / (v.std() + 1e-12), -3, 3)
    return out


def build_dataset(mkt: Market, cfg: Config) -> dict[str, np.ndarray]:
    """特征只用到t日为止的数据；股票池为上市满250日且当日未退市的股票"""
    r = pd.DataFrame(mkt.ret)
    listed = pd.DataFrame(mkt.alive).rolling(250).sum().to_numpy() >= 250
    universe = listed & mkt.alive
    vol20 = r.rolling(20).std().to_numpy()
    mkt_ret = np.array([mkt.ret[t, universe[t]].mean() if universe[t].any() else 0.0 for t in range(cfg.n_days)])
    excess = pd.DataFrame(mkt.ret - mkt_ret[:, None])
    raw = {"rev5": -excess.rolling(5).sum().to_numpy() / (vol20 + 1e-12),
           "mom60": excess.rolling(60).sum().shift(5).to_numpy() / (vol20 + 1e-12),
           "vol20": np.log(vol20 + 1e-12),
           "liq": np.broadcast_to(np.log(mkt.adv), mkt.ret.shape).copy(),
           "quality": mkt.quality}
    universe &= np.all([np.isfinite(v) for v in raw.values()], axis=0)
    feats = {k: zscore(np.nan_to_num(v), universe) for k, v in raw.items()}
    feats["rev5*liq"] = feats["rev5"] * feats["liq"]
    x = np.stack([feats[k] for k in FEATURES], axis=2)
    # 预测目标：t+lag日的收益，减去横截面均值并除以波动率；最后lag日没有目标
    fwd = np.full_like(mkt.ret, np.nan)
    fwd[:-cfg.lag] = mkt.ret[cfg.lag:]
    y = np.zeros_like(fwd)
    for t in range(cfg.n_days - cfg.lag):
        m = universe[t]
        if m.sum() > 10:
            y[t, m] = (fwd[t, m] - fwd[t, m].mean()) / vol20[t, m]
    return {"x": x, "y": y, "universe": universe, "vol20": np.nan_to_num(vol20, nan=0.02), "mkt_ret": mkt_ret}


# ------------------------------------------------------------------ 预测层
class RollingRidge:
    """滚动窗口的混合岭回归；用每日的充分统计量累加，重训练只需一次线性方程组求解"""

    def __init__(self, data: dict[str, np.ndarray], cfg: Config):
        cols = list(range(len(FEATURES))) if cfg.interaction else list(range(len(FEATURES) - 1))
        self.cols, self.cfg = cols, cfg
        x = data["x"][:, :, cols] * data["universe"][:, :, None]
        self.cxx = np.concatenate([np.zeros((1, len(cols), len(cols))), np.einsum("tnk,tnl->tkl", x, x).cumsum(0)])
        self.cxy = np.concatenate([np.zeros((1, len(cols))), np.einsum("tnk,tn->tk", x, data["y"]).cumsum(0)])

    def fit(self, t: int) -> np.ndarray:
        """t日收盘后训练：目标已实现的最后一个特征日为t-lag"""
        end = t - self.cfg.lag + 1
        start = max(0, end - self.cfg.window)
        a = self.cxx[end] - self.cxx[start] + self.cfg.ridge * np.eye(len(self.cols))
        return np.linalg.solve(a, self.cxy[end] - self.cxy[start])

    def predict(self, x_t: np.ndarray, coef: np.ndarray) -> np.ndarray:
        return x_t[:, self.cols] @ coef


# ------------------------------------------------------------------ 信号、组合与执行层
def target_weights(score: np.ndarray, universe: np.ndarray, top_frac: float) -> np.ndarray:
    """只做多：等权持有股票池中预测值最高的top_frac"""
    w = np.zeros(len(score))
    idx = np.flatnonzero(universe)
    if len(idx) >= 20:
        k = max(1, int(round(top_frac * len(idx))))
        w[idx[np.argsort(score[idx])[-k:]]] = 1.0 / k
    return w


def trade(held: np.ndarray, target: np.ndarray, tradable: np.ndarray, alive: np.ndarray, vol: np.ndarray,
          adv: np.ndarray, cfg: Config) -> tuple[np.ndarray, float, float]:
    """从当前持仓向目标调整kappa的比例；停牌股票不动。返回(新持仓, 双边换手, 成本率)"""
    delta = np.where(tradable, cfg.kappa * (target - held), 0.0)
    delta = np.where(alive, delta, 0.0)
    new = held + delta
    if new.sum() > 1.0:                                            # 卖不出停牌股时按比例压缩买入，不加杠杆
        buy = np.clip(delta, 0, None)
        delta -= buy * (new.sum() - 1.0) / buy.sum()
        new = held + delta
    size = np.abs(delta)
    cost = cfg.cost * size.sum() + cfg.impact * np.sum(size * vol * np.sqrt(cfg.capital * size / adv))
    return new, float(size.sum()), float(cost)


def run_system(mkt: Market, data: dict[str, np.ndarray], cfg: Config, first: int, last: int) -> RunResult:
    """在[first, last)区间逐日运行。d日收盘：用d-1日的预测调仓；d+1日：持仓获得收益"""
    model = RollingRidge(data, cfg)
    coef, version = model.fit(first - 1), 1
    held = np.zeros(cfg.n_stocks)
    rows = []
    for d in range(first, last - 1):
        s = d - 1                                                   # 信号日
        if (s - (first - 1)) % cfg.refit == 0 and s > first - 1:
            coef, version = model.fit(s), version + 1
        score = model.predict(data["x"][s], coef)
        uni = data["universe"][s]
        target = target_weights(score, uni & mkt.alive[d], cfg.top_frac)
        step = cfg if d > first else replace(cfg, kappa=1.0)       # 首日一次建仓，之后按kappa调仓
        held, turnover, cost = trade(held, target, mkt.tradable[d], mkt.alive[d], data["vol20"][d], mkt.adv, step)
        r_next = mkt.ret[d + 1]
        gross = float(held @ r_next)
        # 预测层的记录：s日的预测对应d+1日的收益（即目标y[s]），评价时才用到
        m = uni & mkt.alive[d + 1]
        ic = float(np.corrcoef(score[m], data["y"][s, m])[0, 1])
        rank_ic = float(stats.spearmanr(score[m], data["y"][s, m])[0])
        order = np.argsort(score[m])
        q = len(order) // 5
        spread = float(r_next[m][order[-q:]].mean() - r_next[m][order[:q]].mean())
        rows.append({"day": d + 1, "model_version": version, "n_universe": int(uni.sum()),
                     "n_eff": float(1 / np.sum(held ** 2)) if held.any() else 0.0, "invested": float(held.sum()), "ic": ic, "rank_ic": rank_ic,
                     "ls_spread": spread, "turnover": turnover / 2, "cost": cost, "gross": gross, "net": gross - cost,
                     "bench": float(data["mkt_ret"][d + 1])})
        held = held * (1 + r_next)                                  # 持仓随价格漂移；退市股票的仓位按退市价了结
        held = np.where(mkt.alive[min(d + 2, cfg.n_days - 1)], held, 0.0) / (1 + gross)
    return RunResult(log=pd.DataFrame(rows).set_index("day"), weights=held, versions=version)


# ------------------------------------------------------------------ 评价层
def perf(r: np.ndarray) -> dict[str, float]:
    wealth = np.cumprod(1 + r)
    return {"ret": DAYS * r.mean(), "vol": np.sqrt(DAYS) * r.std(), "sharpe": np.sqrt(DAYS) * r.mean() / r.std(),
            "mdd": float(np.max(1 - wealth / np.maximum.accumulate(wealth)))}


def summarize(log: pd.DataFrame) -> dict[str, float]:
    active = (log["net"] - log["bench"]).to_numpy()
    out = {f"net_{k}": v for k, v in perf(log["net"].to_numpy()).items()}
    out |= {f"bench_{k}": v for k, v in perf(log["bench"].to_numpy()).items()}
    out |= {"ic": log["ic"].mean(), "rank_ic": log["rank_ic"].mean(),
            "icir": log["rank_ic"].mean() / log["rank_ic"].std() * np.sqrt(DAYS),
            "ls_ret": DAYS * log["ls_spread"].mean(), "turnover": log["turnover"].mean(),
            "cost": DAYS * log["cost"].mean(), "gross_ret": DAYS * log["gross"].mean(),
            "active_ret": DAYS * active.mean(), "active_ir": np.sqrt(DAYS) * active.mean() / active.std()}
    return out


def choose_config(mkt: Market, data: dict[str, np.ndarray], cfg: Config) -> tuple[Config, pd.DataFrame]:
    """只用验证期：先按RankIC选预测设定，再按净的主动信息比率选调仓速度"""
    rows = []
    for inter in (False, True):
        for window in (250, 500, 750):
            for ridge in (1.0, 100.0, 10000.0):
                c = replace(cfg, interaction=inter, window=window, ridge=ridge)
                s = summarize(run_system(mkt, data, c, cfg.train_end, cfg.valid_end).log)
                rows.append({"interaction": inter, "window": window, "ridge": ridge, "rank_ic": s["rank_ic"]})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["rank_ic"].idxmax()]
    cfg = replace(cfg, interaction=bool(best["interaction"]), window=int(best["window"]), ridge=float(best["ridge"]))
    kappas = {k: summarize(run_system(mkt, data, replace(cfg, kappa=k), cfg.train_end, cfg.valid_end).log)["active_ir"]
              for k in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02)}
    grid.attrs["kappa"] = kappas
    return replace(cfg, kappa=max(kappas, key=kappas.get)), grid


# ------------------------------------------------------------------ 监测与风险层
def calibrate_threshold(a: float, arl: int, reps: int = 400, seed: int = 0) -> float:
    """用模拟确定CUSUM的阈值b，使模型正常时两次误报的平均间隔约为arl个交易日"""
    z = np.random.default_rng(seed).standard_normal((reps, 4 * arl))

    def run_length(b: float) -> float:
        lengths = []
        for row in z:
            s_, n = 0.0, len(row)
            for j, v in enumerate(row):
                s_ = max(0.0, s_ + v - a)
                if s_ > b:
                    n = j + 1
                    break
            lengths.append(n)
        return float(np.mean(lengths))

    lo, hi = 1.0, 60.0
    for _ in range(12):                                             # 二分法
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if run_length(mid) < arl else (lo, mid)
    return round(0.5 * (lo + hi), 1)


def monitor(valid_log: pd.DataFrame, test_log: pd.DataFrame, a: float, b: float) -> list[int]:
    """以验证期的RankIC为基准，对测试期逐日做CUSUM；报警后复位"""
    det = Cusum(valid_log["rank_ic"].mean(), valid_log["rank_ic"].std(), b, a)
    alarms = []
    for day, v in test_log["rank_ic"].items():
        if det.update(v):
            alarms.append(int(day))
            det.s = 0.0
    return alarms


def risk_report(net: np.ndarray, p: float = 0.01) -> pd.DataFrame:
    """策略日净收益的VaR回测：250日历史模拟与EWMA过滤历史模拟"""
    loss, sig = -net, ewma_vol(net)
    z = loss / sig
    rows = []
    for name in ("历史模拟250日", "过滤历史模拟"):
        var = np.full(len(net), np.nan)
        for t in range(500, len(net)):
            var[t] = np.quantile(loss[t - 250:t], 1 - p) if name.startswith("历史") else \
                sig[t] * np.quantile(z[t - 500:t], 1 - p)
        hit = loss[500:] > var[500:]
        rows.append({"方法": name, "突破率%": 100 * hit.mean(), "突破次数": int(hit.sum()), "天数": len(hit),
                     "UC_p值": stats.chi2.sf(lr_uc(hit, p), 1), "IND_p值": stats.chi2.sf(lr_ind(hit), 1),
                     "平均VaR%": 100 * np.nanmean(var)})
    return pd.DataFrame(rows)


def stress_report(mkt: Market, data: dict[str, np.ndarray], res: RunResult, cfg: Config) -> dict[str, float]:
    """对期末持仓：估计市场贝塔，计算市场单日-8%情景的损失，以及压力状态下卖出一半持仓的成本"""
    w, last = res.weights, cfg.n_days - 1
    window = slice(last - 250, last)
    port = mkt.ret[window] @ w
    bench = data["mkt_ret"][window]
    beta = float(np.cov(port, bench)[0, 1] / bench.var())
    worst10 = float(pd.Series(res.log["net"].to_numpy()).rolling(10).sum().min())
    out = {"beta": beta, "scenario_loss": 0.08 * beta, "worst10": -worst10}
    for label, capital in (("1e8", 1e8), ("1e9", 1e9)):
        size = 0.5 * w
        normal = cfg.cost * size.sum() + np.sum(size * data["vol20"][last] * np.sqrt(capital * size / mkt.adv))
        stressed = 3 * cfg.cost * size.sum() + np.sum(size * 2 * data["vol20"][last] * np.sqrt(capital * size / (0.5 * mkt.adv)))
        out |= {f"liq_normal_{label}": float(normal), f"liq_stress_{label}": float(stressed)}
    return out


# ------------------------------------------------------------------ 主流程与报告
def run_case(cfg: Config, seed: int) -> dict:
    mkt = simulate_market(cfg, seed)
    data = build_dataset(mkt, cfg)
    chosen, grid = choose_config(mkt, data, cfg)
    valid = run_system(mkt, data, chosen, cfg.train_end, cfg.valid_end)
    test = run_system(mkt, data, chosen, cfg.valid_end, cfg.n_days)
    return {"mkt": mkt, "data": data, "cfg": chosen, "grid": grid, "valid": valid, "test": test}


def report(case: dict) -> None:
    cfg, log, mkt, data = case["cfg"], case["test"].log, case["mkt"], case["data"]
    grid = case["grid"]
    print(f"验证期选择：交互项={cfg.interaction}，窗口={cfg.window}，岭系数={cfg.ridge:g}，kappa={cfg.kappa}")
    print("  验证期RankIC最高/最低的设定: "
          f"{grid['rank_ic'].max():.4f} / {grid['rank_ic'].min():.4f}；各kappa的净主动IR: "
          + ", ".join(f"{k}: {v:.2f}" for k, v in grid.attrs["kappa"].items()))
    s_valid, s = summarize(case["valid"].log), summarize(log)
    print(f"\n测试期（{len(log)}日，模型版本{case['test'].versions}个，股票池平均{log['n_universe'].mean():.0f}只，"
          f"有效持股数{log['n_eff'].mean():.0f}，平均仓位{log['invested'].mean():.3f}）")
    print("  预测层: " + "  ".join(f"{k}={s[k]:.4f}" for k in ("ic", "rank_ic")) + f"  ICIR={s['icir']:.2f}"
          f"  五分位多空年化{100 * s['ls_ret']:.1f}%  （验证期RankIC={s_valid['rank_ic']:.4f}）")
    print(f"  策略层: 毛收益{100 * s['gross_ret']:.1f}%  成本{100 * s['cost']:.1f}%  净收益{100 * s['net_ret']:.1f}%"
          f"  波动{100 * s['net_vol']:.1f}%  夏普{s['net_sharpe']:.2f}  最大回撤{100 * s['net_mdd']:.1f}%"
          f"  日均单边换手{100 * s['turnover']:.1f}%")
    print(f"  基准（等权股票池）: 收益{100 * s['bench_ret']:.1f}%  波动{100 * s['bench_vol']:.1f}%  夏普{s['bench_sharpe']:.2f}"
          f"  最大回撤{100 * s['bench_mdd']:.1f}%；主动收益{100 * s['active_ret']:.1f}%  主动IR={s['active_ir']:.2f}")

    print("\n分年度：RankIC / 净收益% / 基准% / 主动收益%")
    year = (log.index - log.index[0]) // DAYS + 1
    for y, g in log.groupby(year):
        print(f"  第{y}年  {g['rank_ic'].mean():7.4f}{100 * DAYS * g['net'].mean():8.1f}{100 * DAYS * g['bench'].mean():8.1f}"
              f"{100 * DAYS * (g['net'] - g['bench']).mean():8.1f}")
    pre, post = log[log.index < cfg.break_day], log[log.index >= cfg.break_day]
    print(f"  突变（第{cfg.break_day}日）前后: RankIC {pre['rank_ic'].mean():.4f} -> {post['rank_ic'].mean():.4f}；"
          f"主动收益 {100 * DAYS * (pre['net'] - pre['bench']).mean():.1f}% -> {100 * DAYS * (post['net'] - post['bench']).mean():.1f}%")
    vl = case["valid"].log["rank_ic"]
    a = round(0.25 * vl.mean() / vl.std(), 2)                       # 针对"IC减半"：偏移量的一半
    b = calibrate_threshold(a, arl=5 * DAYS)
    alarms = monitor(case["valid"].log, log, a, b)
    print(f"  CUSUM：验证期RankIC均值{vl.mean():.4f}、标准差{vl.std():.4f}，a={a}，b={b}（正常时约5年误报一次）；"
          f"报警日: {alarms}（测试期起点{log.index[0]}）")

    print("\n按事前市场波动状态（基准的EWMA波动率，三分位）：RankIC / 主动收益% / 净收益波动%")
    sig = pd.Series(ewma_vol(log["bench"].to_numpy()), index=log.index)
    rank = sig.rolling(500, min_periods=250).rank(pct=True)
    for name, m in (("低", rank < 1 / 3), ("中", (rank >= 1 / 3) & (rank < 2 / 3)), ("高", rank >= 2 / 3)):
        g = log[m]
        print(f"  {name}波动（{len(g)}日） {g['rank_ic'].mean():7.4f}{100 * DAYS * (g['net'] - g['bench']).mean():8.1f}"
              f"{100 * np.sqrt(DAYS) * g['net'].std():8.1f}")

    print("\n资金规模：净收益% / 主动IR / 成本%")
    for capital in (1e7, 1e8, 1e9, 5e9, 2e10):
        ss = summarize(run_system(mkt, data, replace(cfg, capital=capital), cfg.valid_end, cfg.n_days).log)
        print(f"  {capital / 1e8:7.1f}亿元 {100 * ss['net_ret']:7.1f}{ss['active_ir']:7.2f}{100 * ss['cost']:7.1f}")
    naive = summarize(run_system(mkt, data, replace(cfg, kappa=1.0), cfg.valid_end, cfg.n_days).log)
    print(f"  对照：kappa=1（每日完全调仓）净收益{100 * naive['net_ret']:.1f}%，主动IR={naive['active_ir']:.2f}，"
          f"换手{100 * naive['turnover']:.1f}%，成本{100 * naive['cost']:.1f}%")

    print("\n风险层：策略日净收益的99% VaR回测")
    print(risk_report(log["net"].to_numpy()).round(3).to_string(index=False))
    st = stress_report(mkt, data, case["test"], cfg)
    print(f"  期末持仓贝塔 {st['beta']:.2f}；市场单日-8%情景损失 {100 * st['scenario_loss']:.1f}%；"
          f"历史最差10日净损失 {100 * st['worst10']:.1f}%")
    print(f"  卖出一半持仓的成本：1亿元 正常{100 * st['liq_normal_1e8']:.2f}% / 压力{100 * st['liq_stress_1e8']:.2f}%；"
          f"10亿元 正常{100 * st['liq_normal_1e9']:.2f}% / 压力{100 * st['liq_stress_1e9']:.2f}%")

    rng = np.random.default_rng(0)
    placebo = []
    for _ in range(10):                                             # 安慰剂：打乱训练目标在股票间的对应关系
        y_fake = data["y"].copy()
        for t in range(cfg.n_days):
            idx = np.flatnonzero(data["universe"][t])
            y_fake[t, idx] = y_fake[t, rng.permutation(idx)]
        pl = summarize(run_system(mkt, data | {"y": y_fake}, cfg, cfg.valid_end, cfg.n_days).log)
        placebo.append((100 * pl["ls_ret"], 100 * pl["active_ret"], 100 * pl["cost"]))
    pm, ps = np.mean(placebo, axis=0), np.std(placebo, axis=0)
    print(f"\n安慰剂检验（训练目标被打乱，10次）：五分位多空年化{pm[0]:.1f}%（标准差{ps[0]:.1f}），"
          f"主动收益{pm[1]:.1f}%（标准差{ps[1]:.1f}），成本{pm[2]:.1f}%")

    survivors = mkt.alive[-1]
    span = slice(cfg.valid_end + 1, cfg.n_days)
    biased = np.array([mkt.ret[t, data["universe"][t] & survivors].mean() for t in range(span.start, span.stop)])
    print(f"\n幸存者偏差：只用期末仍存续的股票计算等权基准，年化收益{100 * DAYS * biased.mean():.1f}%"
          f"（正确的时点股票池为{100 * s['bench_ret']:.1f}%）")
    log.round(6).to_csv("ch8_system_case_log.csv")
    wealth = pd.DataFrame({"net": np.cumprod(1 + log["net"]), "bench": np.cumprod(1 + log["bench"]),
                           "ic120": log["rank_ic"].rolling(120).mean()})
    print("\n绘图数据（每60日）：day / 策略净值 / 基准净值 / 120日平均RankIC")
    for day, row in wealth.iloc[::60].iterrows():
        print(f"  {day - log.index[0]:5d} {row['net']:.3f} {row['bench']:.3f} {row['ic120']:.4f}")


def robustness(cfg: Config, seeds: range) -> None:
    rows = []
    for seed in seeds:
        case = run_case(cfg, seed)
        s = summarize(case["test"].log)
        rows.append({"seed": seed, "kappa": case["cfg"].kappa, "window": case["cfg"].window,
                     "rank_ic": s["rank_ic"], "net_sharpe": s["net_sharpe"], "bench_sharpe": s["bench_sharpe"],
                     "active_ret": 100 * s["active_ret"], "active_ir": s["active_ir"]})
    df = pd.DataFrame(rows)
    print(f"\n稳健性：{len(df)}个随机种子（各自独立完成验证期选择与测试期运行）")
    print(df.round(3).to_string(index=False))
    print("  均值: " + "  ".join(f"{k}={df[k].mean():.3f}" for k in ("rank_ic", "net_sharpe", "bench_sharpe", "active_ret", "active_ir"))
          + f"；主动IR为正的种子 {int((df['active_ir'] > 0).sum())}/{len(df)}")


def main() -> None:
    cfg = Config()
    report(run_case(cfg, seed=0))
    robustness(cfg, range(1, 11))


if __name__ == "__main__":
    main()
