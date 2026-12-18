"""
第8章 配对交易策略：配对选择、退出规则与多配对组合（模拟数据）

资产池：30个资产分属5个行业，对数价格由市场趋势、行业趋势与个体成分构成。
  每个行业有2对真正协整的资产（共10对），其余资产只与同行业资产共享趋势（相关但不协整）；
  每对协整关系每年以15%的概率永久破裂（价差变为随机游走）。
流程（滚动）：用过去252日（形成期）选出10个配对并估计对冲系数与价差的均值、标准差，
  在随后126日（交易期）按阈值规则交易，期末平仓，再重新选择。
比较：(1) 四种选择方法——收益相关系数、标准化价格距离、协整检验统计量、以及
      "按交易期收益事后挑选"（前视）；(2) 四种退出规则——仅价差回归、加止损、加最长持有期、两者都加。
运行：python ch8_pairs_strategy_experiment.py   （约1分钟）
"""
from __future__ import annotations

import numpy as np

DAYS, YEARS = 252, 10
N_SECTORS, PER_SECTOR = 5, 6
FORM, TRADE, K_PAIRS = 252, 126, 10
Z_OPEN, Z_CLOSE, COST = 2.0, 0.5, 5e-4
EG_CRIT = -3.34                        # Engle-Granger检验5%临界值（两个变量、含常数项）


def simulate(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回对数价格(T×N)、真实配对列表、每对关系破裂的时点（未破裂为T）"""
    rng = np.random.default_rng(seed)
    t_len, n = YEARS * DAYS, N_SECTORS * PER_SECTOR
    market = np.cumsum(0.008 * rng.standard_normal(t_len))
    p = np.empty((t_len, n))
    pairs, breaks = [], []
    for s in range(N_SECTORS):
        sector = market + np.cumsum(0.008 * rng.standard_normal(t_len))
        base = s * PER_SECTOR
        for k in range(2):                                     # 两对协整资产
            trend = sector + np.cumsum(0.006 * rng.standard_normal(t_len))
            beta = rng.uniform(0.8, 1.25)
            brk = t_len
            draws = rng.random(YEARS) < 0.15
            if draws.any():
                brk = (int(np.argmax(draws)) + rng.random()) * DAYS
            brk = int(min(brk, t_len))
            u = np.zeros(t_len)
            e = 0.005 * rng.standard_normal(t_len)
            for t in range(1, t_len):
                u[t] = (1.0 if t >= brk else 0.95) * u[t - 1] + e[t]
            a, b = base + 2 * k, base + 2 * k + 1
            p[:, a] = trend + 0.5 * u
            p[:, b] = beta * trend - 0.5 * u
            pairs.append((a, b))
            breaks.append(brk)
        for k in range(4, PER_SECTOR):                         # 只共享行业趋势的资产
            p[:, base + k] = sector + np.cumsum(0.007 * rng.standard_normal(t_len))
    return p, np.array(pairs), np.array(breaks)


def formation_stats(pf: np.ndarray, ii: np.ndarray, jj: np.ndarray) -> dict[str, np.ndarray]:
    """形成期统计量：对每个候选配对回归 p_i = a + b p_j + u"""
    x, y = pf[:, jj], pf[:, ii]
    xm, ym = x.mean(0), y.mean(0)
    b = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    a = ym - b * xm
    u = y - a - b * x
    du, lag = np.diff(u, axis=0), u[:-1]
    rho = (lag * du).sum(0) / (lag ** 2).sum(0)
    se = np.sqrt(((du - rho * lag) ** 2).sum(0) / (len(du) - 1) / (lag ** 2).sum(0))
    ret = np.diff(pf, axis=0)
    corr = np.corrcoef(ret.T)[ii, jj]
    norm = pf - pf[0]
    ssd = ((norm[:, ii] - norm[:, jj]) ** 2).sum(0)
    return {"a": a, "b": b, "sd": u.std(0, ddof=2), "df_t": rho / se, "corr": corr, "ssd": ssd}


def trade_period(pt: np.ndarray, ii: np.ndarray, jj: np.ndarray, st: dict[str, np.ndarray],
                 z_stop: float | None, max_hold: int | None) -> np.ndarray:
    """交易期内每个配对的逐日净收益：参数固定为形成期估计，t日收盘的仓位获得t到t+1的收益"""
    z = (pt[:, ii] - st["a"] - st["b"] * pt[:, jj]) / st["sd"]
    spread_ret = (np.diff(pt[:, ii], axis=0) - st["b"] * np.diff(pt[:, jj], axis=0)) / (1 + np.abs(st["b"]))
    n_days, n_pairs = z.shape
    state, held = np.zeros(n_pairs), np.zeros(n_pairs)
    locked = np.zeros(n_pairs, dtype=bool)
    pnl = np.zeros((n_days - 1, n_pairs))
    for t in range(n_days - 1):
        zt = np.abs(z[t])
        locked &= zt >= Z_CLOSE                                # 止损或到期后须等价差回到平仓区间
        close = (state != 0) & (zt < Z_CLOSE)
        forced = np.zeros(n_pairs, dtype=bool)
        if z_stop is not None:
            forced |= (state != 0) & (zt > z_stop)
        if max_hold is not None:
            forced |= (state != 0) & (held >= max_hold)
        locked |= forced
        can_open = (state == 0) & ~locked & (zt > Z_OPEN)
        if z_stop is not None:
            can_open &= zt < z_stop
        new = np.where(close | forced, 0.0, state)
        new = np.where(can_open, -np.sign(z[t]), new)
        pnl[t] = new * spread_ret[t] - COST * np.abs(new - state)
        held = np.where(new != 0, held + 1, 0)
        state = new
    pnl[-1] -= COST * np.abs(state)                            # 期末平仓
    return pnl


EXITS = {"仅价差回归": (None, None), "加止损(|z|>4)": (4.0, None),
         "加最长持有期(60日)": (None, 60), "止损+最长持有期": (4.0, 60)}
SELECTORS = ("收益相关系数", "价格距离", "协整检验", "协整检验(2年形成期)", "相关筛选+协整检验",
             "事后挑选(前视)", "真实协整对")
FORM_LONG, PRESCREEN = 504, 30


def run_seed(seed: int) -> dict:
    p, true_pairs, breaks = simulate(seed)
    n = p.shape[1]
    ii, jj = np.triu_indices(n, k=1)
    true_idx = {(a, b): k for k, (a, b) in enumerate(map(tuple, true_pairs))}
    is_true = np.array([(a, b) in true_idx for a, b in zip(ii, jj)])
    brk = np.array([breaks[true_idx[(a, b)]] if (a, b) in true_idx else 0 for a, b in zip(ii, jj)])
    port = {s: [] for s in SELECTORS}
    exits = {e: [] for e in EXITS}
    worst = {e: [] for e in EXITS}
    precision = {s: [] for s in SELECTORS[:5]}
    n_pass, n_pass_true = [], []
    for start in range(FORM_LONG, len(p) - TRADE, TRADE):
        st = formation_stats(p[start - FORM:start], ii, jj)
        st2 = formation_stats(p[start - FORM_LONG:start], ii, jj)
        pt = p[start - 1:start + TRADE]                        # 含形成期最后一日，便于计算首日收益
        pnl = {e: trade_period(pt, ii, jj, st, *args) for e, args in EXITS.items()}
        base = pnl["仅价差回归"]
        base2 = trade_period(pt, ii, jj, st2, None, None)
        screened = np.argsort(-st["corr"])[:PRESCREEN]         # 先按相关系数初筛，再按检验统计量排序
        intact = is_true & (brk >= start + TRADE)              # 整个交易期内关系仍然成立
        alive = is_true & (brk > start)
        picks = {
            "收益相关系数": np.argsort(-st["corr"])[:K_PAIRS],
            "价格距离": np.argsort(st["ssd"])[:K_PAIRS],
            "协整检验": np.argsort(st["df_t"])[:K_PAIRS],
            "协整检验(2年形成期)": np.argsort(st2["df_t"])[:K_PAIRS],
            "相关筛选+协整检验": screened[np.argsort(st["df_t"][screened])[:K_PAIRS]],
            "事后挑选(前视)": np.argsort(-base.sum(0))[:K_PAIRS],
            "真实协整对": np.flatnonzero(alive),
        }
        for s, idx in picks.items():
            src = base2 if s == "协整检验(2年形成期)" else base
            port[s].append(src[:, idx].mean(1) if len(idx) else np.zeros(len(src)))
            if s in precision:
                precision[s].append(np.mean(intact[idx]))
        eg = picks["相关筛选+协整检验"]
        for e in EXITS:
            exits[e].append(pnl[e][:, eg].mean(1))
            worst[e].append(pnl[e][:, eg].sum(0).min())
        passed = st["df_t"] < EG_CRIT
        n_pass.append(passed.sum())
        n_pass_true.append((passed & alive).sum())

    def stats(chunks: list[np.ndarray]) -> tuple[float, float, float]:
        r = np.concatenate(chunks)
        w = np.cumsum(r)
        return (r.mean() / r.std(ddof=1) * np.sqrt(DAYS), r.mean() * DAYS,
                float(np.max(np.maximum.accumulate(w) - w)))

    return {"port": {s: stats(v) for s, v in port.items()}, "exits": {e: stats(v) for e, v in exits.items()},
            "worst": {e: float(np.min(v)) for e, v in worst.items()},
            "precision": {s: float(np.mean(v)) for s, v in precision.items()},
            "n_pass": float(np.mean(n_pass)), "n_pass_true": float(np.mean(n_pass_true)),
            "n_candidates": len(ii)}


def main(n_seeds: int = 50) -> None:
    res = [run_seed(s) for s in range(n_seeds)]
    print(f"候选配对数 {res[0]['n_candidates']}；形成期协整检验在5%水平通过的平均个数 "
          f"{np.mean([r['n_pass'] for r in res]):.1f}，其中真实协整对 {np.mean([r['n_pass_true'] for r in res]):.1f}")
    print(f"\n配对选择方法（每期选{K_PAIRS}对，退出规则：仅价差回归）")
    print(f"{'':20s}{'命中率':>8s}{'夏普':>8s}{'年化收益%':>10s}{'最大回撤%':>10s}")
    for s in SELECTORS:
        m = np.mean([r["port"][s] for r in res], axis=0)
        prec = np.mean([r["precision"][s] for r in res]) if s in res[0]["precision"] else float("nan")
        print(f"{s:18s}{prec:8.2f}{m[0]:8.2f}{100 * m[1]:10.2f}{100 * m[2]:10.2f}")
    print("\n退出规则（相关筛选+协整检验选出的配对）")
    print(f"{'':18s}{'夏普':>8s}{'年化收益%':>10s}{'最大回撤%':>10s}{'单对单期最差%':>12s}")
    for e in EXITS:
        m = np.mean([r["exits"][e] for r in res], axis=0)
        print(f"{e:16s}{m[0]:8.2f}{100 * m[1]:10.2f}{100 * m[2]:10.2f}{100 * np.mean([r['worst'][e] for r in res]):12.2f}")


if __name__ == "__main__":
    main()
