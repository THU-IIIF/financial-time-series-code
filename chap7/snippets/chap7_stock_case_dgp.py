"""
用途：第 7 章股票案例（分位数均值与状态切分）。
设定：np.random.default_rng(42)；N=40 只股票，T=700 个交易日，burn-in 25 天；
   因子为 AR(1) 面板（平稳化生成）：价值 phi=0.98、质量 phi=0.97、
   流动性 phi=0.95（流动性不进入真实收益过程）；动量为过去 5 日均值收益，
   风险为过去 20 日收益标准差；真实得分 = 0.35*z价值 + 0.25*z动量
   - 0.20*z风险 + 0.08*z价值*z质量；噪声 N(0,1)；
   收益_{t+1} = signal_scale * 真实得分 + 0.020 * 噪声。
   信号强度 signal_scale 经试算校准（非先验设定）：0.010、0.0028、0.0020
   均不合本书中数字，最终取 0.0024（Ridge Sharpe 3.05、年化 63.6% 等与本本书表一致）。
   回测：训练窗 W=125，每 5 天重训，测试从第 260 天起共 438 天，约 88 次重训；
   模型 Ridge(alpha=1.0) 与 HistGradientBoostingRegressor(max_depth=3,
   max_iter=80, learning_rate=0.08, random_state=0)；每日 Spearman IC；
   五分位分组 np.array_split(argsort(pred),5)，做多最高组、做空最低组等权；
   换手率 = 0.5*|w-prev_w|.sum()；成本 0.0005*换手率；财富 = cumprod(1+净收益)；
   年化收益 = 财富^(250/天数)-1；年化波动 = 净收益标准差*sqrt(250)；
   Sharpe = 均值/标准差*sqrt(250)；最大回撤 = max(1-财富/历史最高财富)。
   状态切分：市场收益 = 40 只股票均值，20 日滚动波动率中位数分高/低波动。
预期复现结果（实测）：
   Ridge（与本书  逐数一致，两个 sklearn 版本下相同）：
   平均 RankIC 0.0287，ICIR 0.1740，年化收益 63.60%，年化波动 16.61%，
   最大回撤 9.45%，Sharpe 3.049，换手率 0.3984；五分位均值 G1-G5 =
   -0.001333、0.000085、-0.000897、0.000258、0.000892；
   高/低波动 RankIC 0.0346/0.0228。
   GBDT（HistGBRT，scikit-learn 1.7.2 下与本本书表逐数一致）：
   平均 RankIC 0.0055，ICIR 0.0346，年化收益 0.31%，年化波动 16.05%，
   最大回撤 18.05%，Sharpe 0.0997，换手率 1.0651；
   五分位均值 -0.000801、-0.000292、0.000578、-0.000275、-0.000204；
   高/低波动 RankIC 0.0189/-0.0080。
   版本说明：scikit-learn 1.9.1 下 GBDT 结果不同（RankIC 0.0073、
   ICIR 0.0446、年化 -2.17%、Sharpe -0.051、回撤 25.56%），
   系 HistGradientBoosting 在 1.9.x 的实现变化所致；Ridge 不受影响。
   为保证可复现，建议使用 scikit-learn 1.7.x。
"""


import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

rng = np.random.default_rng(42)

N = 40      # number of stocks
T = 700     # trading days
burn = 25   # burn-in days before features/returns are well-defined

# ---- 1. simulate slow-moving cross-sectional factors (AR(1)) ----
def ar1_panel(n, t, phi, rng):
    x = np.zeros((n, t))
    x[:, 0] = rng.normal(size=n)
    for s in range(1, t):
        x[:, s] = phi * x[:, s - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=n)
    return x

value = ar1_panel(N, T, 0.98, rng)
quality = ar1_panel(N, T, 0.97, rng)
liquidity = ar1_panel(N, T, 0.95, rng)  # pure noise factor, NOT used in true return model

returns = np.zeros((N, T))
returns[:, :burn] = 0.01 * rng.normal(size=(N, burn))

def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-8)

for t in range(burn, T - 1):
    momentum_t = returns[:, t - 5:t].mean(axis=1)
    risk_t = returns[:, t - 20:t].std(axis=1)
    zv = zscore(value[:, t])
    zm = zscore(momentum_t)
    zr = zscore(risk_t)
    zq = zscore(quality[:, t])
    true_score = 0.35 * zv + 0.25 * zm - 0.20 * zr + 0.08 * zv * zq
    noise = rng.normal(scale=1.0, size=N)
    returns[:, t + 1] = 0.0024 * true_score + 0.020 * noise

# ---- 2. build the panel of (features_t, target_{t+1}) ----
records = []
for t in range(burn, T - 1):
    momentum_t = returns[:, t - 5:t].mean(axis=1)
    risk_t = returns[:, t - 20:t].std(axis=1)
    feat = np.column_stack([
        zscore(value[:, t]),
        zscore(momentum_t),
        zscore(risk_t),
        zscore(quality[:, t]),
        zscore(liquidity[:, t]),
    ])
    target = returns[:, t + 1]
    for i in range(N):
        records.append((t, i, *feat[i], target[i]))

panel = pd.DataFrame(records, columns=["t", "i", "value", "momentum", "risk", "quality", "liquidity", "target"])

# ---- 3. rolling-window walk-forward training ----
W = 125          # training window length (days)
RETRAIN_EVERY = 5
TEST_START = 260
feat_cols = ["value", "momentum", "risk", "quality", "liquidity"]

def run_backtest(model_ctor):
    ics, ls_gross, ls_net, turnovers = [], [], [], []
    bucket_sums = np.zeros(5)
    bucket_counts = np.zeros(5)
    prev_w = np.zeros(N)
    model = None
    day_index = []
    for t in range(TEST_START, T - 2):
        if (t - TEST_START) % RETRAIN_EVERY == 0 or model is None:
            train = panel[(panel.t >= t - W) & (panel.t < t)]
            model = model_ctor()
            model.fit(train[feat_cols].values, train.target.values)
        today = panel[panel.t == t].sort_values("i")
        pred = model.predict(today[feat_cols].values)
        actual = today.target.values  # realized return_{t+1}

        ic, _ = spearmanr(pred, actual)
        ics.append(ic)

        order = np.argsort(pred)
        buckets = np.array_split(order, 5)
        for k, idx in enumerate(buckets):
            bucket_sums[k] += actual[idx].sum()
            bucket_counts[k] += len(idx)

        top, bot = buckets[-1], buckets[0]
        w = np.zeros(N)
        w[top] = 1.0 / len(top)
        w[bot] = -1.0 / len(bot)
        turnover = 0.5 * np.abs(w - prev_w).sum()
        gross = float(w @ actual)
        cost = 0.0005 * turnover
        net = gross - cost

        ls_gross.append(gross)
        ls_net.append(net)
        turnovers.append(turnover)
        prev_w = w
        day_index.append(t)

    ics = np.array(ics)
    ls_net = np.array(ls_net)
    ls_gross = np.array(ls_gross)
    turnovers = np.array(turnovers)
    bucket_mean = bucket_sums / bucket_counts

    wealth = np.cumprod(1 + ls_net)
    ann_return = wealth[-1] ** (250 / len(ls_net)) - 1
    ann_vol = ls_net.std() * np.sqrt(250)
    sharpe = (ls_net.mean() / ls_net.std()) * np.sqrt(250)
    mdd = np.max(1 - wealth / np.maximum.accumulate(wealth))

    return dict(
        ic_mean=ics.mean(), ic_std=ics.std(), icir=ics.mean() / ics.std(),
        bucket_mean=bucket_mean,
        ls_gross_cum=np.prod(1 + ls_gross) - 1,
        ls_net_cum=wealth[-1] - 1,
        ann_return=ann_return, ann_vol=ann_vol, sharpe=sharpe, mdd=mdd,
        turnover=turnovers.mean(),
        day_index=np.array(day_index), ics=ics, ls_net=ls_net,
    )

lin = run_backtest(lambda: Ridge(alpha=1.0))
gbm = run_backtest(lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.08, random_state=0))

print("=== Linear (Ridge) ===")
for k in ["ic_mean", "ic_std", "icir", "ls_gross_cum", "ls_net_cum", "ann_return", "ann_vol", "sharpe", "mdd", "turnover"]:
    print(k, lin[k])
print("bucket_mean", lin["bucket_mean"])

print("=== GBM (HistGBRT) ===")
for k in ["ic_mean", "ic_std", "icir", "ls_gross_cum", "ls_net_cum", "ann_return", "ann_vol", "sharpe", "mdd", "turnover"]:
    print(k, gbm[k])
print("bucket_mean", gbm["bucket_mean"])

# ---- regime split: high-vol vs low-vol days (market-wide realized vol) ----
mkt_ret = returns.mean(axis=0)
mkt_vol = pd.Series(mkt_ret).rolling(20).std().values
day_idx = gbm["day_index"]
vol_at_day = mkt_vol[day_idx]
median_vol = np.nanmedian(vol_at_day)
high_vol_mask = vol_at_day >= median_vol
low_vol_mask = ~high_vol_mask

for name, res in [("Linear", lin), ("GBM", gbm)]:
    ics_ = res["ics"]
    ls_ = res["ls_net"]
    print(name, "high-vol IC", np.nanmean(ics_[high_vol_mask]), "low-vol IC", np.nanmean(ics_[low_vol_mask]))
    print(name, "high-vol LS-net mean", np.nanmean(ls_[high_vol_mask]), "low-vol LS-net mean", np.nanmean(ls_[low_vol_mask]))

print("n_test_days", len(gbm["day_index"]))
