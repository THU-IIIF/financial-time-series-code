"""
用途：第 7 章 DeFi 案例。
   交易规则为 Ridge/HGBR 双模型循环，corr 为 Ridge 口径。
设定：120 天 × 288 个 5 分钟窗口 = 34560 窗口/种子，5 个种子 (0-4)；
   CEX 价格服从随机波动率过程：对数波动偏离 = 慢 AR(1)(phi 0.9998,
   SD 0.40) + 快 AR(1)(phi 0.99, SD 0.20)；gas 对数 = log 20 +
   0.6*慢波动 EWM(halflife 2000) + AR(1)(phi 0.98, SD 0.40)；
   知情需求 u 为 AR(1)(phi 0.3, SD 1.0)，与下一窗口收益的相关系数
   rho = 0.10；r_cex = sigma*(rho*u_lag + sqrt(1-rho^2)*N) - 0.5*sigma^2；
   恒定乘积池：费率 phi = 0.05%，初始 TVL 1 亿（Y），p0 = 2000；
   流动性均值回复（速度 0.002），高波动时流出（-0.0006*h[t-1]），
   冲击 SD 0.003；每窗口交换笔数 Poisson（均值 12，随波动升、随 gas 降），
   单笔规模对数正态（中位数 5000，对数 SD 1.2）；影子订单 Q = 10000，
   在窗口内随机时点执行（不改变池子），记录买卖双向滑点；
   套利者把池价推回含手续费与 gas 的无套利区间。
   信息集：M = [ret, ret_lag1, ret_1h, log_rv_1h, log_rv_1d]；
   O 增加 [log_volume, log_count, nfi, nfi_1h, log_avg_size, log_tvl,
   dlog_liq_1h, theory_impact, log_gas]；M+O+C 再加价差 spread。
   模型：Ridge(alpha=1.0)；HGBR(max_iter=150, learning_rate=0.05,
   max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0，
   未设 random_state——同一数据上拟合两次预测完全相同，已验证其
   本地确定性；见下方版本说明）。
   滚动：训练窗 14 天（4032 窗口），逐日重估，标签须在预测时点前实现；
   每种子 106 个样本外日、30528 个样本外预测。
预期复现结果（与本书一致）：
   收益 R2_oos(%)：M Ridge 0.34、HGBR -3.73；M+O Ridge 0.10、HGBR -3.84；
     M+O+C Ridge 1.54、HGBR -2.28；方向准确率 M+O+C Ridge 55.6%、HGBR 53.7%。
   买入冲击 R2_oos(%)：M+O Ridge -0.06、HGBR -3.77；M+O+C Ridge 1.03、
     HGBR -2.61；理论基准 MAE 11.08 bp；影子订单平均滑点 2.15 bp、SD 17.2 bp；
     理论冲击均值约 1.7 bp。
   交易规则（bp/天，M+O+C）：Ridge 方向规则换手 237.6、在市 100%、
     毛收益 918.7、成本 3804.3、净 -2885.6；冲击过滤 18.7、3.7%、11.4、
     302.5、-291.1；静态阈值与净收益规则均为 0。HGBR 方向规则换手 236.6、
     100%、559.7、3628.3、-3068.6；冲击过滤 87.8、18.0%、14.1、1286.2、
     -1272.1；静态阈值 0.45、82.4%、9.1、6.5、2.5；净收益规则 0.15、
     99.3%、3.9、2.5、1.4。价差标准差 5.49 bp。
     注意：本书交易表两行来自同一轮运行（同时算 Ridge 与
     HGBR）。
   收益预测与买入滑点的相关系数 0.105：指 Ridge 预测收益与实现买入滑点
     的相关（corr(r_hat_Ridge, PI_buy) = 0.105）；
     5 种子复算均值 0.1049（各种子 0.1076/0.1825/0.0597/0.0829/0.0920）。
     注意代码只打印 Ridge 口径。
   LP 决策（bp/天）：始终在池 -0.75（1.37）、100%；朴素预测 0.09（0.70）、
     56%、相对始终 +0.84（0.83）、4/5 改善；HAR Ridge 0.30（0.52）、45%、
     +1.06（0.89）、4/5；完美先见 1.58（0.33）、71%、+2.33（1.37）、5/5。
     LP 预测-实现相关 0.14（朴素 0.10）。
   复现说明（scikit-learn 1.7.2，约 10 分钟）：
   Ridge 全部数字、LP 表、统计表 M/M+O Ridge 行与本书逐数一致；HGBR 在
   14/15 特征信息集上与预期值有小幅偏离（M+O R2 -3.90 vs 预期 -3.84；
   M+O+C -2.13 vs -2.28；交易表 HGBR 方向规则毛收益 572.1 vs 559.7、
   净 -3053.3 vs -3068.6；静态阈值与净收益规则毛收益符号翻转：
   -1.9 vs +9.1、-3.5 vs +3.9——两规则日均仅 0.45/0.15 笔，毛收益为
   极少数交易的和，对预测微差敏感）。偏离源于 sklearn 版本间
   HGBR 实现差异，非代码错误。运行约 6-8 分钟（2 核）。
"""
from __future__ import annotations

"""
第7章 链上预测与DeFi应用实战：收益率、价格冲击与流动性提供决策（模拟数据）

数据生成（每个5分钟窗口）：
  * 波动率由慢、快两个AR(1)分量驱动；网络费用（gas）与慢波动分量正相关；
  * 中心化交易所（CEX）价格服从随机波动率过程，不可观测的"知情需求"u_{t-1}对下一窗口收益有微弱预测力；
  * 恒定乘积池（费率φ）先吸收噪声与知情交易的净流量，再由套利者把池价推回
    含手续费与gas的无套利区间；流动性L_t随波动上升而流出（LP撤资）；
  * 在每个窗口中随机时点执行一笔规模为Q的"影子订单"（不改变池子），记录其相对于
    下单时池价的滑点（含自身价格冲击与下单到成交之间的价格漂移）。
预测与评价：
  * 滚动样本外（14天训练窗口、逐日重估、剔除标签尚未实现的样本）预测下一窗口收益与价格冲击；
  * 把预测转换为方向交易规则并扣除手续费、价格冲击与gas；
  * 以"手续费收入-方差/8"结构预测做逐日流动性提供决策。
运行：python ch7_defi_case_experiment.py   （5个随机种子，2核约6-8分钟）
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # 避免多进程与OpenMP线程争用

from dataclasses import dataclass                      # noqa: E402
from multiprocessing import Pool                       # noqa: E402
from typing import Callable                            # noqa: E402

import numpy as np                                     # noqa: E402
import pandas as pd                                    # noqa: E402
from sklearn.dummy import DummyRegressor               # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import Ridge                 # noqa: E402
from sklearn.pipeline import make_pipeline             # noqa: E402
from sklearn.preprocessing import StandardScaler       # noqa: E402

BPS = 1e4


@dataclass(frozen=True)
class Config:
    days: int = 120
    bins_per_day: int = 288            # 5分钟窗口
    fee: float = 0.0005                # 手续费率φ（0.05%费率档）
    p0: float = 2000.0                 # 初始价格（每单位X值多少Y）
    tvl0: float = 1.0e8                # 初始总锁仓价值（以Y计）
    base_vol: float = 0.0025           # 5分钟基准波动率（约4.2%日波动）
    informed_rho: float = 0.10         # 知情需求对下一窗口CEX收益的相关系数
    swaps_per_bin: float = 12.0        # 基准交换笔数
    swap_median: float = 5000.0        # 单笔交换规模中位数（Y）
    order_size: float = 1.0e4          # 影子订单规模Q（Y）
    gas_units: float = 1.5e5           # 单笔交换消耗的gas
    arb_notional: float = 1.0e5        # 套利交易的典型规模（用于把gas折算为比例成本）
    impact_cap: float = 2.0            # 冲击过滤阈值γ（基点）
    lp_switch_cost: float = 0.5        # 进出流动性池的成本（基点）
    train_days: int = 14
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)


CFG = Config()

PRICE = ["ret", "ret_lag1", "ret_1h", "log_rv_1h", "log_rv_1d"]
ONCHAIN = ["log_volume", "log_count", "nfi", "nfi_1h", "log_avg_size",
           "log_tvl", "dlog_liq_1h", "theory_impact", "log_gas"]
INFOSETS = {"M": PRICE, "M+O": PRICE + ONCHAIN, "M+O+C": PRICE + ONCHAIN + ["spread"]}


# ---------------------------------------------------------------- 数据生成
def ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    """平稳标准差为sd的零均值AR(1)序列"""
    shocks = rng.standard_normal(n) * sd * np.sqrt(1 - phi ** 2)
    out = np.empty(n)
    out[0] = rng.standard_normal() * sd
    for t in range(1, n):
        out[t] = phi * out[t - 1] + shocks[t]
    return out


def simulate_pool(cfg: Config, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = cfg.days * cfg.bins_per_day
    h = ar1(rng, n, 0.9998, 0.40) + ar1(rng, n, 0.99, 0.20)      # 对数波动偏离
    h_slow_proxy = pd.Series(h).ewm(halflife=2000).mean().to_numpy()
    sigma = cfg.base_vol * np.exp(h)
    log_gas = np.log(20.0) + 0.6 * h_slow_proxy + ar1(rng, n, 0.98, 0.40)
    u = ar1(rng, n, 0.3, 1.0)                                     # 不可观测的知情需求
    u_lag = np.r_[0.0, u[:-1]]
    rho = cfg.informed_rho
    r_cex = sigma * (rho * u_lag + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)) - 0.5 * sigma ** 2
    q_cex = np.log(cfg.p0) + np.cumsum(r_cex)

    # 流动性：均值回复，并在高波动时流出
    log_l_bar = np.log(cfg.tvl0 / (2 * np.sqrt(cfg.p0)))
    log_l = np.empty(n)
    log_l[0] = log_l_bar
    liq_shock = 0.003 * rng.standard_normal(n)
    for t in range(1, n):
        log_l[t] = log_l[t - 1] + 0.002 * (log_l_bar - log_l[t - 1]) - 0.0006 * h[t - 1] + liq_shock[t]
    liq = np.exp(log_l)

    # 噪声与知情交易：先逐笔抽样，再按窗口聚合
    lam = cfg.swaps_per_bin * np.exp(0.8 * h - 0.3 * (log_gas - np.log(20.0)))
    counts = rng.poisson(lam)
    sizes = np.exp(np.log(cfg.swap_median) + 1.2 * rng.standard_normal(counts.sum()))
    buy_prob = np.repeat(0.5 + 0.25 * np.tanh(u), counts)
    signed = np.where(rng.random(counts.sum()) < buy_prob, sizes, -sizes)   # 正号：投入Y买入X
    owner = np.repeat(np.arange(n), counts)
    noise_vol = np.bincount(owner, weights=sizes, minlength=n)
    noise_flow = np.bincount(owner, weights=signed, minlength=n)

    gas_usd = np.exp(log_gas) * 1e-9 * cfg.gas_units * np.exp(q_cex)
    band = -np.log(1 - cfg.fee) + gas_usd / cfg.arb_notional       # 含gas的无套利区间半宽（对数）
    sq = np.empty(n)                                               # 窗口结束时池价的平方根
    arb_flow = np.empty(n)
    sq_prev = np.sqrt(cfg.p0)
    for t in range(n):
        sq_flow = max(sq_prev + noise_flow[t] / liq[t], 1e-6)     # Δy = L·Δ√p
        q_end = np.clip(2 * np.log(sq_flow), q_cex[t] - band[t], q_cex[t] + band[t])
        sq[t] = np.exp(q_end / 2)
        arb_flow[t] = liq[t] * (sq[t] - sq_flow)                   # 套利者净投入的Y
        sq_prev = sq[t]
    sq_start = np.r_[np.sqrt(cfg.p0), sq[:-1]]

    # 影子订单：在窗口内随机时点成交，参考价为下单时（上一窗口结束）的池价
    q_pre = 2 * np.log(sq_start) + rng.random(n) * 2 * (np.log(sq) - np.log(sq_start))
    sq_pre = np.exp(q_pre / 2)
    p_ref = sq_start ** 2
    sq_buy = sq_pre + cfg.order_size / liq
    pi_buy = sq_pre * sq_buy / p_ref - 1                            # 买入：成交均价高于参考价的比例
    dx = cfg.order_size / p_ref
    sq_sell = 1 / (1 / sq_pre + dx / liq)
    pi_sell = 1 - liq * (sq_pre - sq_sell) / dx / p_ref            # 卖出：成交均价低于参考价的比例

    volume = noise_vol + np.abs(arb_flow)
    tvl_start = 2 * liq * sq_start
    return pd.DataFrame({
        "price": sq ** 2, "cex_price": np.exp(q_cex), "liquidity": liq, "tvl": 2 * liq * sq,
        "volume": volume, "swap_count": counts + (np.abs(arb_flow) > 0),
        "net_flow": noise_flow + arb_flow, "gas": np.exp(log_gas), "gas_usd": gas_usd,
        "pi_buy": pi_buy * BPS, "pi_sell": pi_sell * BPS,
        "fee_yield": cfg.fee * volume / tvl_start * BPS,
    })


# ---------------------------------------------------------------- 特征与标签
def build_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """所有特征只使用t时刻及之前的观测"""
    out = pd.DataFrame(index=df.index)
    ret = np.log(df["price"]).diff() * BPS
    out["ret"] = ret
    out["ret_lag1"] = ret.shift(1)
    out["ret_1h"] = ret.rolling(12).sum()
    out["log_rv_1h"] = np.log(ret.pow(2).rolling(12).mean() + 1e-4)
    out["log_rv_1d"] = np.log(ret.pow(2).rolling(cfg.bins_per_day).mean() + 1e-4)
    out["log_volume"] = np.log1p(df["volume"])
    out["log_count"] = np.log1p(df["swap_count"])
    out["nfi"] = df["net_flow"] / (df["volume"] + 1.0)             # 式(方向性指标)，分母加1避免为零
    out["nfi_1h"] = out["nfi"].rolling(12).mean()
    out["log_avg_size"] = np.log1p(df["volume"] / (df["swap_count"] + 1))
    out["log_tvl"] = np.log(df["tvl"])
    out["dlog_liq_1h"] = np.log(df["liquidity"]).diff(12)
    lam = cfg.order_size / (df["tvl"] / 2)                          # λ = Q / y
    out["theory_impact"] = lam / (1 + lam) * BPS
    out["log_gas"] = np.log(df["gas"])
    out["spread"] = np.log(df["price"] / df["cex_price"]) * BPS
    out["y_ret"] = ret.shift(-1)                                    # 标签：下一窗口收益 r_{t+1}
    out["y_pi_buy"] = df["pi_buy"].shift(-1)
    out["y_pi_sell"] = df["pi_sell"].shift(-1)
    out["gas_frac_next"] = (df["gas_usd"] / cfg.order_size * BPS).shift(-1)
    out["gas_frac"] = df["gas_usd"] / cfg.order_size * BPS
    return out


# ---------------------------------------------------------------- 滚动预测
ModelFactory = Callable[[], object]
MODELS: dict[str, ModelFactory] = {
    "Mean": lambda: DummyRegressor(strategy="mean"),
    "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "HGBR": lambda: HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=50, l2_regularization=1.0),
}


def rolling_forecast(x: np.ndarray, y: np.ndarray, make_model: ModelFactory,
                     cfg: Config, horizon: int = 1) -> np.ndarray:
    """逐日重估的滚动样本外预测；训练集只含标签在预测时点前已经实现的样本"""
    bpd, window = cfg.bins_per_day, cfg.train_days * cfg.bins_per_day
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    pred = np.full(len(y), np.nan)
    for start in range(window, len(y), bpd):
        train = np.arange(start - window, start - horizon + 1)    # 行t的标签在t+h时刻实现
        train = train[ok[train]]
        test = np.arange(start, min(start + bpd, len(y)))
        test = test[np.isfinite(x[test]).all(axis=1)]
        model = make_model()
        model.fit(x[train], y[train])
        pred[test] = model.predict(x[test])
    return pred


def r2_oos(y: np.ndarray, pred: np.ndarray, bench: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(pred) & np.isfinite(bench)
    return 1 - np.sum((y[m] - pred[m]) ** 2) / np.sum((y[m] - bench[m]) ** 2)


def direction_acc(y: np.ndarray, pred: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(pred) & (y != 0)
    return float(np.mean(np.sign(y[m]) == np.sign(pred[m])))


# ---------------------------------------------------------------- 交易规则
def backtest(position: np.ndarray, r_next: np.ndarray, cost_buy: np.ndarray,
             cost_sell: np.ndarray, days: float) -> dict[str, float]:
    """R_net = w_t r_{t+1} - 单边成本 × |w_t - w_{t-1}|（按单位订单近似）"""
    trade = np.diff(np.r_[0.0, position])
    cost = np.where(trade > 0, cost_buy, cost_sell) * np.abs(trade)
    gross = position * r_next
    return {"trades_per_day": np.abs(trade).sum() / days, "in_market": np.mean(position != 0),
            "gross": gross.sum() / days, "cost": cost.sum() / days, "net": (gross - cost).sum() / days}


def trading_rules(f: pd.DataFrame, r_hat: np.ndarray, pi_buy_hat: np.ndarray,
                  pi_sell_hat: np.ndarray, cfg: Config) -> dict[str, dict[str, float]]:
    fee = cfg.fee * BPS
    d = np.sign(r_hat)
    c_static = fee + f["theory_impact"].to_numpy() + f["gas_frac"].to_numpy()   # t时刻已知的静态成本
    c_hat = fee + np.where(d > 0, pi_buy_hat, pi_sell_hat) + f["gas_frac"].to_numpy()
    n = len(r_hat)
    w_sign = d
    w_filter = d * (np.where(d > 0, pi_buy_hat, pi_sell_hat) < cfg.impact_cap)
    w_band, w_net = np.zeros(n), np.zeros(n)
    for t in range(n):
        prev_b = w_band[t - 1] if t else 0.0
        w_band[t] = d[t] if abs(r_hat[t]) > 2 * c_static[t] else prev_b             # 不交易区间
        prev_n = w_net[t - 1] if t else 0.0
        w_net[t] = d[t] if abs(r_hat[t]) > abs(d[t] - prev_n) * c_hat[t] else prev_n
    r_next = f["y_ret"].to_numpy()
    cost_buy = fee + f["y_pi_buy"].to_numpy() + f["gas_frac_next"].to_numpy()
    cost_sell = fee + f["y_pi_sell"].to_numpy() + f["gas_frac_next"].to_numpy()
    days = n / cfg.bins_per_day
    rules = {"sign": w_sign, "impact_filter": w_filter, "static_band": w_band, "net_rule": w_net}
    return {k: backtest(w, r_next, cost_buy, cost_sell, days) for k, w in rules.items()}


# ---------------------------------------------------------------- 流动性提供决策
def daily_lp_table(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    day = np.arange(len(df)) // cfg.bins_per_day
    hourly = np.log(df["price"].to_numpy()[11::12])
    hourly_ret = np.diff(np.r_[np.log(cfg.p0), hourly])
    rv = pd.Series(hourly_ret ** 2).groupby(np.arange(len(hourly_ret)) // 24).sum().to_numpy()
    g = df.groupby(day)
    p_start = np.r_[cfg.p0, g["price"].last().to_numpy()[:-1]]
    ratio = g["price"].last().to_numpy() / p_start
    out = pd.DataFrame({
        "fee": g["fee_yield"].sum().to_numpy(),                     # 基点
        "il": (2 * np.sqrt(ratio) / (1 + ratio) - 1) * BPS,         # 式(无常损失)
        "rv": rv * BPS,                                            # 小时收益实现方差（基点）
        "log_gas": np.log(g["gas"].mean().to_numpy()),
        "dlog_liq": np.log(g["liquidity"].last()).diff().to_numpy(),
    })
    out["lp_excess"] = out["fee"] + out["il"]
    return out


def lp_forecast(daily: pd.DataFrame, min_days: int) -> tuple[np.ndarray, np.ndarray]:
    """两种预测：前一日数值（naive）与HAR型Ridge；返回预期LP超额 E[fee] - E[RV]/8"""
    feats = pd.DataFrame({
        "lf1": np.log(daily["fee"]), "lf7": np.log(daily["fee"]).rolling(7).mean(),
        "lv1": np.log(daily["rv"]), "lv7": np.log(daily["rv"]).rolling(7).mean(),
        "gas": daily["log_gas"], "dliq": daily["dlog_liq"],
    })
    x = feats.to_numpy()
    naive = np.r_[np.nan, (daily["fee"] - daily["rv"] / 8).to_numpy()[:-1]]
    ridge = np.full(len(daily), np.nan)
    for d in range(min_days, len(daily)):
        rows = np.arange(0, d - 1)                                   # 特征在d-1日及以前，标签在d-1日及以前实现
        rows = rows[np.isfinite(x[rows]).all(axis=1)]
        fc = []
        for target in ("fee", "rv"):
            y = np.log(daily[target].to_numpy())[rows + 1]
            m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x[rows], y)
            resid_var = np.var(y - m.predict(x[rows]))
            fc.append(np.exp(m.predict(x[[d - 1]])[0] + resid_var / 2))   # 对数正态偏差修正
        ridge[d] = fc[0] - fc[1] / 8
    return naive, ridge


def lp_rules(daily: pd.DataFrame, cfg: Config) -> dict[str, dict[str, float]]:
    min_days = cfg.train_days
    naive, ridge = lp_forecast(daily, min_days)
    test = np.arange(min_days, len(daily))
    y = daily["lp_excess"].to_numpy()[test]
    rules = {"always": np.ones(len(test)), "naive": (naive[test] > 0).astype(float),
             "ridge": (ridge[test] > 0).astype(float), "oracle": (y > 0).astype(float)}
    res = {}
    for k, w in rules.items():
        switches = np.abs(np.diff(np.r_[1.0, w]))
        pnl = w * y - cfg.lp_switch_cost * switches * (k != "oracle")
        res[k] = {"excess": pnl.mean(), "in_pool": w.mean(), "cum": pnl.cumsum()}
    res["corr"] = {"naive": np.corrcoef(naive[test], y)[0, 1], "ridge": np.corrcoef(ridge[test], y)[0, 1]}
    return res


# ---------------------------------------------------------------- 主流程
def run_seed(seed: int) -> dict:
    cfg = CFG
    raw = simulate_pool(cfg, seed)
    f = build_features(raw, cfg)
    start = cfg.train_days * cfg.bins_per_day
    res: dict = {"seed": seed, "ret": {}, "pi": {}}
    y = f["y_ret"].to_numpy()
    preds = {}
    base = rolling_forecast(f[PRICE].to_numpy(), y, MODELS["Mean"], cfg)
    for name, cols in INFOSETS.items():
        for model in ("Ridge", "HGBR"):
            p = rolling_forecast(f[cols].to_numpy(), y, MODELS[model], cfg)
            preds[(name, model)] = p
            res["ret"][(name, model)] = (r2_oos(y, p, base), direction_acc(y, p))
    theory = f["theory_impact"].to_numpy()
    pi_preds = {}
    for side in ("buy", "sell"):
        yp = f[f"y_pi_{side}"].to_numpy()
        for name in ("M+O", "M+O+C"):
            for model in ("Ridge", "HGBR"):
                if side == "sell" and name != "M+O+C":
                    continue
                p = rolling_forecast(f[INFOSETS[name]].to_numpy(), yp, MODELS[model], cfg)
                pi_preds[(side, name, model)] = p
                m = np.isfinite(p) & np.isfinite(yp)
                res["pi"][(side, name, model)] = (r2_oos(yp, p, theory), np.mean(np.abs(yp[m] - p[m])))
        m = np.isfinite(pi_preds[(side, "M+O+C", "HGBR")]) & np.isfinite(yp)
        res["pi"][(side, "theory", "-")] = (0.0, np.mean(np.abs(yp[m] - theory[m])))
        res["pi"][(side, "mean", "-")] = (float(np.mean(yp[m])), float(np.std(yp[m])))
    sl = slice(start, len(f) - 1)
    ft = f.iloc[sl].reset_index(drop=True)
    res["trade"] = {}
    for model in ("Ridge", "HGBR"):
        rules = trading_rules(ft, preds[("M+O+C", model)][sl], pi_preds[("buy", "M+O+C", model)][sl],
                              pi_preds[("sell", "M+O+C", model)][sl], cfg)
        res["trade"].update({(model, k): v for k, v in rules.items()})
    res["spread_sd"] = float(np.std(f["spread"].to_numpy()[sl]))
    res["corr_pred_pi"] = float(np.corrcoef(preds[("M+O+C", "Ridge")][sl], ft["y_pi_buy"])[0, 1])
    res["lp"] = lp_rules(daily_lp_table(raw, cfg), cfg)
    return res


def main() -> None:
    with Pool(2) as pool:
        results = pool.map(run_seed, CFG.seeds)

    def summarize(values: list[float]) -> str:
        v = np.asarray(values)
        return f"{v.mean():8.4f} ({v.std(ddof=1):.4f}) +{np.sum(v > 0)}/{len(v)}"

    print("== 收益率预测：R2_oos(相对滚动均值, %)  方向准确率(%)")
    for key in results[0]["ret"]:
        r2 = [100 * r["ret"][key][0] for r in results]
        da = [100 * r["ret"][key][1] for r in results]
        print(f"{key[0]:6s} {key[1]:6s} R2 {summarize(r2)}  DA {np.mean(da):.2f} ({np.std(da, ddof=1):.2f})")
    print("\n== 价格冲击预测：R2_oos(相对理论公式, %)  MAE(bps)")
    for key in results[0]["pi"]:
        a = [r["pi"][key][0] for r in results]
        b = [r["pi"][key][1] for r in results]
        scale = 1 if key[1] in ("theory", "mean") else 100
        print(f"{key[0]:5s} {key[1]:6s} {key[2]:6s} {summarize([scale * v for v in a])}  MAE/sd {np.mean(b):.3f}")
    print("\n== 交易规则（M+O+C信息集；以单位名义本金计的每日累计，bps）")
    for rule in results[0]["trade"]:
        row = {k: np.mean([r["trade"][rule][k] for r in results]) for k in results[0]["trade"][rule]}
        nets = [r["trade"][rule]["net"] for r in results]
        print(f"{rule[0]:6s}{rule[1]:14s} " + " ".join(f"{k}={v:9.3f}" for k, v in row.items())
              + f"  net sd={np.std(nets, ddof=1):.3f}")
    print(f"spread sd (bps): {np.mean([r['spread_sd'] for r in results]):.3f}; "
          f"corr(r_hat_Ridge, PI_buy) = {np.mean([r['corr_pred_pi'] for r in results]):.3f}")
    print("\n== 流动性提供决策（每日LP超额, bps）")
    for rule in ("always", "naive", "ridge", "oracle"):
        ex = [r["lp"][rule]["excess"] for r in results]
        inp = np.mean([r["lp"][rule]["in_pool"] for r in results])
        diff = [r["lp"][rule]["excess"] - r["lp"]["always"]["excess"] for r in results]
        print(f"{rule:7s} excess {summarize(ex)} in_pool={inp:.2f} vs_always {summarize(diff)}")
    for k in ("naive", "ridge"):
        print(f"corr({k} forecast, realized) = {np.mean([r['lp']['corr'][k] for r in results]):.3f}")
    cum = pd.DataFrame({k: results[0]["lp"][k]["cum"] for k in ("always", "naive", "ridge", "oracle")})
    cum.to_csv("defi_case_lp_cum_seed0.csv", index_label="test_day")


if __name__ == "__main__":
    main()
