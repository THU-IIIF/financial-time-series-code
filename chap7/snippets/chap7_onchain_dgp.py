"""
用途：第 7 章链上信息可得时间与错位对齐。
设定：明确标注为模拟的日频加密市场，6 年、全年交易，20 个随机种子；
   活跃地址增长对次日收益影响极弱；交易所净流入与当日收益同期负相关
   并抬高次日波动；网络拥堵（Gas 滚动 z 值）对次日波动影响较弱；
   稳定币净流入与净流入高度相关但不含额外信息；波动有高、低两种持续状态。
预期复现结果（实测，20 种子）：
   ret_M0 -0.0051 (se 0.0013)；ret_M1 -0.0084 (se 0.0018)；
   ret_leak 0.1238 (se 0.0049)；vol_M0 0.5834 (se 0.0089)；
   vol_M1 0.6315 (se 0.0089)；vol_M1_noSF 0.6315；
   corr_nf_r_same -0.3565；corr_nf_r_next 0.0005；corr_nf_sf 0.7996；
   ret_M1-ret_M0 -0.0033（4/20 改善）；vol_M1-vol_M0 +0.0481（20/20 改善）；
   vol_M1-vol_M1_noSF -0.0000。
   与本书  一致（同期相关 -0.36、次日相关 0.0005、
   错位 R^2 -0.008 -> 0.124、波动 +0.048、稳定币相关 0.80）。
注意：本脚本只含 Ridge 口径的 M0/M1 实验；书  的
   “模型 x 信息集”大表（Ridge/LightGBM/序列网络，10 种子）来自另一脚本
   chap7_crypto_forecast_dgp.py，不在本文件。
"""
from __future__ import annotations


"""
第7章 链上数据与市场预测：信息可得时间与分目标的增量检验

模拟一个日频加密资产市场（明确标注为模拟）：
  - 交易所净流入 NF_t 与当日收益同期负相关（流入交易所多为准备卖出），并抬高次日波动；
  - 活跃地址增长 dAA_t 对次日收益只有极弱的正向影响；
  - 稳定币净流入 SF_t 与 NF_t 高度相关，但不含额外信息。
检验：(1) 链上变量对收益与波动两个目标的增量价值；(2) 日度链上统计量若按
"事件日期"而非"可得日期"对齐，会产生多大的虚假预测能力。
运行：python ch7_onchain_experiment.py
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_DAYS, TRAIN = 2190, 1095          # 6年日频（加密市场全年交易），前3年训练


def simulate(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = N_DAYS + 50
    attention = np.zeros(n)
    for t in range(1, n):
        attention[t] = 0.97 * attention[t - 1] + 0.1 * rng.normal()
    d_aa = 0.5 * np.diff(attention, prepend=0.0) + 0.02 * rng.normal(size=n)   # 活跃地址增长率
    nf = rng.normal(size=n)                                                     # 标准化的交易所净流入
    sf = 0.8 * nf + 0.6 * rng.normal(size=n)                                    # 稳定币净流入（与NF相关）
    log_sig = np.full(n, np.log(0.035))
    r = np.zeros(n)
    for t in range(1, n):
        log_sig[t] = (0.1 * np.log(0.035) + 0.9 * log_sig[t - 1]
                      + 0.08 * nf[t - 1] + 0.12 * rng.normal())                 # 昨日净流入抬高今日波动
        sig = np.exp(log_sig[t])
        r[t] = 0.02 * sig * d_aa[t - 1] / 0.05 - 0.4 * sig * nf[t] + sig * rng.normal()
    rv = np.exp(2 * log_sig) * rng.chisquare(24, n) / 24                        # 由小时收益计算的日实现方差
    s = slice(50, n)
    return {"r": r[s], "rv": rv[s], "d_aa": d_aa[s], "nf": nf[s], "sf": sf[s]}


def lagmean(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out[k - 1:] = (c[k:] - c[:-k]) / k
    return out


def oos_r2(X: np.ndarray, y: np.ndarray) -> float:
    """前半样本估计，后半样本评价；基准为训练期均值（式r2_oos）"""
    ok = ~np.isnan(X).any(1) & ~np.isnan(y)
    idx = np.arange(len(y))
    tr, te = ok & (idx < TRAIN), ok & (idx >= TRAIN)
    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[tr], y[tr])
    e1 = y[te] - m.predict(X[te])
    e0 = y[te] - y[tr].mean()
    return 1 - (e1 @ e1) / (e0 @ e0)


def run(seed: int) -> dict[str, float]:
    d = simulate(seed)
    lrv = np.log(d["rv"])
    nxt = lambda x: np.r_[x[1:], np.nan]                  # t+1 期取值（目标）
    y_ret, y_vol = nxt(d["r"]), nxt(lrv)
    market = [d["r"], lagmean(d["r"], 7), lrv, lagmean(lrv, 7), lagmean(lrv, 30)]
    onchain = [d["d_aa"], d["nf"], lagmean(d["nf"], 7), d["sf"]]
    X0 = np.column_stack(market)
    X1 = np.column_stack(market + onchain)
    # 错误对齐：把第 t+1 日才能完整统计的净流入当作 t 日特征
    X_leak = np.column_stack(market + [d["d_aa"], nxt(d["nf"]), lagmean(d["nf"], 7), d["sf"]])
    return {
        "ret_M0": oos_r2(X0, y_ret), "ret_M1": oos_r2(X1, y_ret), "ret_leak": oos_r2(X_leak, y_ret),
        "vol_M0": oos_r2(X0, y_vol), "vol_M1": oos_r2(X1, y_vol),
        "vol_M1_noSF": oos_r2(np.column_stack(market + onchain[:3]), y_vol),
        "corr_nf_r_same": np.corrcoef(d["nf"], d["r"])[0, 1],
        "corr_nf_r_next": np.corrcoef(d["nf"][:-1], d["r"][1:])[0, 1],
        "corr_nf_sf": np.corrcoef(d["nf"], d["sf"])[0, 1],
    }


def main(seeds=range(20)) -> None:
    R = [run(s) for s in seeds]
    S = len(R)
    for k in R[0]:
        v = np.array([r[k] for r in R])
        print(f"{k:<16}{v.mean():8.4f}  (se {v.std(ddof=1) / np.sqrt(S):.4f})")
    for a, b in (("ret_M1", "ret_M0"), ("vol_M1", "vol_M0"), ("vol_M1", "vol_M1_noSF")):
        dlt = np.array([r[a] - r[b] for r in R])
        print(f"{a}-{b}: {dlt.mean():+.4f} (se {dlt.std(ddof=1) / np.sqrt(S):.4f}, >0 in {(dlt > 0).sum()}/{S})")


if __name__ == "__main__":
    main()
