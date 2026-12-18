"""
用途：第 7 章链上特征的原始水平 vs 状态表示。
设定：日频模拟加密市场，2190 天（6 年），训练 1095 天，滚动窗口 W=90；
   市场规模每年增长约 70%；储备偏离（AR 0.95）与 DI（tanh AR）驱动
   次日对数波动；特征：市场组 [当日对数 RV、7 日、30 日]，
   原始组 +[储备水平、净流入原始值]，状态组 +[储备 z 值（90 日滚动 z）、DI]；
   模型 Ridge 与 LightGBM；20 个种子。
预期复现结果（实测，20 种子）：
   次日对数 RV 的样本外 R^2：市场组 Ridge 0.8591、LGBM 0.8325；
   +原始链上 Ridge 0.6403（仅 2/20 改善）、LGBM 0.8243（4/20 改善）；
   +状态链上 Ridge 0.8711（20/20 改善）、LGBM 0.8438（20/20 改善）。
   状态-原始差值：Ridge +0.2309（20/20），LGBM +0.0196（19/20）。
   测试期储备水平超出训练期最大值的比例 0.80；原始 Ridge 的标准误 0.0712。
   与本书  一致（0.859/0.640/0.871；0.833/0.824/0.844；80%）。
"""
from __future__ import annotations


"""
第7章 链上特征构造：存量的状态化与流量的方向化

模拟一个规模持续增长的日频加密市场（明确标注为模拟）：
  - 交易所储备（存量）随市场规模上升，其相对近90日水平的偏离抬高次日波动；
  - 交易所流入、流出（流量）的规模随市场增长，方向性失衡同样影响次日波动。
比较两种特征表示在样本外的表现：
  原始表示：储备对数水平 + 净流入原值；状态化表示：储备滚动z值 + 方向性指标DI。
运行：python ch7_onchain_features_experiment.py
"""

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_DAYS, TRAIN, W = 2190, 1095, 90      # 6年日频，前3年训练；状态化窗口90日


def rolling_z(x: np.ndarray, w: int) -> np.ndarray:
    """仅用 t-w+1..t 的数据计算的滚动z值"""
    out = np.full_like(x, np.nan)
    for t in range(w - 1, len(x)):
        seg = x[t - w + 1:t + 1]
        out[t] = (x[t] - seg.mean()) / (seg.std(ddof=1) + 1e-12)
    return out


def trailing_mean(x: np.ndarray, k: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full_like(x, np.nan)
    out[k - 1:] = (c[k:] - c[:-k]) / k
    return out


def simulate(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = N_DAYS + W
    log_size = np.cumsum(0.0015 + 0.02 * rng.normal(size=n))          # 市场规模：年均增长约70%
    dev = np.zeros(n)                                                  # 储备相对常态的偏离
    di = np.zeros(n)                                                   # 方向性失衡（-1..1）
    for t in range(1, n):
        dev[t] = 0.95 * dev[t - 1] + 0.05 * rng.normal()
        di[t] = np.tanh(0.5 * np.arctanh(np.clip(di[t - 1], -0.99, 0.99)) + 0.4 * rng.normal())
    log_reserve = log_size + dev                                       # 存量：随规模增长
    total_flow = np.exp(log_size + 0.3 * rng.normal(size=n))           # 总流量：随规模增长
    inflow, outflow = total_flow * (1 + di) / 2, total_flow * (1 - di) / 2
    dev_z = dev / dev.std()
    log_sig = np.full(n, np.log(0.035))
    for t in range(1, n):
        log_sig[t] = (0.1 * np.log(0.035) + 0.9 * log_sig[t - 1] + 0.06 * dev_z[t - 1]
                      + 0.10 * di[t - 1] + 0.10 * rng.normal())
    rv = np.exp(2 * log_sig) * rng.chisquare(24, n) / 24
    s = slice(W, n)
    return {"rv": rv[s], "log_reserve": log_reserve[s], "inflow": inflow[s], "outflow": outflow[s]}


def features(d: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    lrv = np.log(d["rv"])
    nf = d["inflow"] - d["outflow"]
    tf = d["inflow"] + d["outflow"]
    f = {
        "lrv": lrv, "lrv7": trailing_mean(lrv, 7), "lrv30": trailing_mean(lrv, 30),
        "reserve_level": d["log_reserve"],                 # 存量原始水平
        "nf_raw": nf,                                      # 流量原始值（量纲随规模增长）
        "reserve_z": rolling_z(d["log_reserve"], W),       # 存量状态化：相对近90日的位置
        "di": nf / (tf + 1e-12),                           # 流量方向化：DI_t
    }
    y = np.r_[lrv[1:], np.nan]                             # 次日对数实现方差
    return f, y


def oos_r2(model, X: np.ndarray, y: np.ndarray) -> float:
    ok = ~np.isnan(X).any(1) & ~np.isnan(y)
    idx = np.arange(len(y))
    tr, te = ok & (idx < TRAIN), ok & (idx >= TRAIN)
    model.fit(X[tr], y[tr])
    e1, e0 = y[te] - model.predict(X[te]), y[te] - y[tr].mean()
    return 1 - (e1 @ e1) / (e0 @ e0)


SETS = {"market": ["lrv", "lrv7", "lrv30"],
        "raw": ["lrv", "lrv7", "lrv30", "reserve_level", "nf_raw"],
        "state": ["lrv", "lrv7", "lrv30", "reserve_z", "di"]}
MODELS = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
          "LGBM": lambda: lgb.LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.03,
                                            min_child_samples=50, verbose=-1, random_state=0)}


def main(seeds=range(20)) -> None:
    res = {(m, s): [] for m in MODELS for s in SETS}
    range_share = []
    for seed in seeds:
        f, y = features(simulate(seed))
        for m, make in MODELS.items():
            for s, cols in SETS.items():
                res[(m, s)].append(oos_r2(make(), np.column_stack([f[c] for c in cols]), y))
        lvl = f["reserve_level"]
        range_share.append(np.mean(lvl[TRAIN:] > np.nanmax(lvl[:TRAIN])))   # 测试期超出训练区间的比例
    for (m, s), v in res.items():
        v = np.array(v)
        print(f"{m:<6}{s:<7} OOS R2 {v.mean():7.4f} (se {v.std(ddof=1) / np.sqrt(len(v)):.4f})")
    for m in MODELS:
        for a, b in (("raw", "market"), ("state", "market"), ("state", "raw")):
            dlt = np.array(res[(m, a)]) - np.array(res[(m, b)])
            print(f"  {m} {a}-{b}: {dlt.mean():+.4f} (better in {(dlt > 0).sum()}/{len(dlt)})")
    print("测试期储备水平超出训练期最大值的比例: %.2f" % np.mean(range_share))


if __name__ == "__main__":
    main()
