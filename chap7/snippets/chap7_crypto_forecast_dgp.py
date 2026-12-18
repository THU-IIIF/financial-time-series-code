"""
用途：第 7 章链上信息集 x 模型预测对比。
   关键修正：初版序列网络
   （MLP，目标未标准化）训练发散，收益目标改善率低至 -662.79%、
   波动目标 -194.66%，与本书中数字完全不符；编辑改为
   TransformedTargetRegressor（目标也用 StandardScaler 标准化），
   alpha 由 1e-2 改为 1.0，max_iter 300 改为 500，
   validation_fraction 0.2，并删除两行无用代码（e0/del e0）。
   本书 SeqNN 数字（-16.4%/-41.6%/51.5%/38.3%）来自修正后版本。
设定：日频模拟加密市场，2190 天（6 年），训练窗 730 天，每 90 天重训，
   13 个测试窗口，10 个种子；信息集 M=[当日与 7 日收益、当日/7 日/30 日
   对数 RV]，O=[活跃地址增长、净流入、DI、稳定币净流入、Gas z]，
   M+O 为两者合并；模型 Ridge(alpha=1.0)、LightGBM(n_estimators=200,
   max_depth=3, learning_rate=0.03, min_child_samples=50, subsample=0.8,
   subsample_freq=1, random_state=0)、序列网络 MLP（窗口 L=10 展开，
   hidden (32,)，alpha=1.0，max_iter=500，early_stopping，
   validation_fraction=0.2，random_state=0，目标标准化）；目标为次日收益
   与次日对数 RV；基准为历史均值（收益用过去 365 天均值，波动用过去
   30 天对数 RV 均值）。
预期复现结果（实测，10 种子，scikit-learn 1.7.2）：
   收益目标（MSE 相对历史均值的改善率 = 样本外 R^2）：
     Ridge M -1.41%、O -0.86%、M+O -2.25%；
     LightGBM M -4.74%、O -3.76%、M+O -5.44%；
     序列网络 M -16.42%、M+O -41.62%（O 组无序列网络）。
   波动目标：Ridge M +59.42%、O -24.03%、M+O +64.57%；
     LightGBM M +55.44%、O -27.93%、M+O +60.05%；
     序列网络 M +51.47%、M+O +38.34%。
   稳定性（130 个窗口）：波动目标 Ridge M+O 优于 M 的窗口占 94%，
   LightGBM 占 88%；收益目标分别为 35%、45%。
   状态分组（波动目标）：Ridge 低/高波动改善 +12.72%/+12.99%，
   LightGBM +9.94%/+11.19%；收益目标 LightGBM 高波动 +0.04%、
   低波动 -1.61%。
   消融（LightGBM，波动目标，移除后 MSE 上升）：活动组 -0.21%，
   资金流组 +8.84%，网络组 +3.32%，仅稳定币 -0.24%。
   分裂增益重要性：当日对数 RV 0.690、7 日 0.157、30 日 0.018
   （三者合计约 85%），净流入 0.057，Gas z 0.033，稳定币 0.012，DI 0.000。
   与本书  一致。
"""
from __future__ import annotations


"""
第7章 链上数据与价格/波动率预测：信息集 × 模型 的样本外对比、稳定性、状态分组与消融

模拟一个日频加密资产市场（明确标注为模拟，结构延续前两个小节）：
  - 活跃地址增长 dAA 对次日收益只有极弱的正向影响；
  - 交易所净流入 NF（及方向性指标DI）与当日收益同期负相关，并抬高次日波动；
  - 网络拥堵（Gas的滚动z值）对次日波动有较弱的正向影响；
  - 稳定币净流入 SF 与 NF 高度相关，不含额外信息；
  - 波动存在高、低两种持续状态。
运行：python ch7_crypto_forecast_experiment.py   （约1--2分钟）
"""

import warnings

import lightgbm as lgb
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

N_DAYS = 2190                 # 6年（全年交易）
TRAIN_W = 730                 # 滚动训练窗口2年
REFIT = 90                    # 每90天重新训练，也是稳定性分析的窗口长度
FIRST_TEST = 1095             # 后3年为样本外
SEQ_L = 10                    # 序列输入长度


def trailing_mean(x: np.ndarray, k: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full_like(x, np.nan)
    out[k - 1:] = (c[k:] - c[:-k]) / k
    return out


def rolling_z(x: np.ndarray, w: int) -> np.ndarray:
    m = trailing_mean(x, w)
    m2 = trailing_mean(x ** 2, w)
    sd = np.sqrt(np.maximum(m2 - m ** 2, 1e-12))
    return (x - m) / sd


def simulate(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = N_DAYS + 60
    attention = np.zeros(n)
    for t in range(1, n):
        attention[t] = 0.97 * attention[t - 1] + 0.1 * rng.normal()
    d_aa = 0.5 * np.diff(attention, prepend=0.0) + 0.02 * rng.normal(size=n)
    nf = rng.normal(size=n)
    total_flow = np.exp(0.3 * rng.normal(size=n))
    di = np.tanh(0.6 * nf)                                  # 方向性指标，与净流入单调相关
    sf = 0.8 * nf + 0.6 * rng.normal(size=n)                # 与NF相关、不含额外信息
    log_gas = np.zeros(n)
    for t in range(1, n):
        log_gas[t] = 0.9 * log_gas[t - 1] + 0.3 * rng.normal()
    regime = np.zeros(n)                                    # 0=低波动, 1=高波动 的持续状态
    for t in range(1, n):
        regime[t] = regime[t - 1] if rng.random() > 0.01 else 1 - regime[t - 1]
    gas_z = (log_gas - log_gas.mean()) / log_gas.std()
    base = np.log(0.03) + 0.5 * regime
    log_sig = base.copy()
    r = np.zeros(n)
    for t in range(1, n):
        log_sig[t] = (0.15 * base[t] + 0.85 * log_sig[t - 1] + 0.08 * nf[t - 1]
                      + 0.04 * gas_z[t - 1] + 0.12 * rng.normal())
        sig = np.exp(log_sig[t])
        r[t] = 0.02 * sig * d_aa[t - 1] / 0.05 - 0.4 * sig * nf[t] + sig * rng.normal()
    rv = np.exp(2 * log_sig) * rng.chisquare(24, n) / 24     # 日实现方差（24个小时收益）
    s = slice(60, n)
    return {"r": r[s], "rv": rv[s], "d_aa": d_aa[s], "nf": nf[s], "di": di[s], "sf": sf[s],
            "log_gas": log_gas[s], "total_flow": total_flow[s], "regime": regime[s]}


def build(d: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    lrv = np.log(d["rv"])
    f = {
        # 市场信息
        "r": d["r"], "r7": trailing_mean(d["r"], 7),
        "lrv": lrv, "lrv7": trailing_mean(lrv, 7), "lrv30": trailing_mean(lrv, 30),
        # 链上：活动、资金流、网络
        "d_aa": d["d_aa"],
        "nf": d["nf"], "di": d["di"], "sf": d["sf"],
        "gas_z": rolling_z(d["log_gas"], 90),
    }
    nxt = lambda x: np.r_[x[1:], np.nan]
    y = {"ret": nxt(d["r"]), "vol": nxt(lrv)}
    return f, y


GROUPS = {"market": ["r", "r7", "lrv", "lrv7", "lrv30"],
          "activity": ["d_aa"], "flow": ["nf", "di", "sf"], "network": ["gas_z"]}
ONCHAIN = GROUPS["activity"] + GROUPS["flow"] + GROUPS["network"]
INFOSETS = {"M": GROUPS["market"], "O": ONCHAIN, "M+O": GROUPS["market"] + ONCHAIN}


def make_model(kind: str):
    if kind == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "GBDT":
        return lgb.LGBMRegressor(n_estimators=200, max_depth=3, learning_rate=0.03,
                                 min_child_samples=50, subsample=0.8, subsample_freq=1,
                                 verbose=-1, random_state=0)
    if kind == "SeqNN":                      # 目标也需标准化，否则小尺度收益难以训练
        net = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0,
                                                           max_iter=500, early_stopping=True,
                                                           validation_fraction=0.2, random_state=0))
        return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())
    raise ValueError(kind)


def windowed(X: np.ndarray, L: int) -> np.ndarray:
    T, p = X.shape
    out = np.full((T, L * p), np.nan)
    for lag in range(L):
        out[lag:, lag * p:(lag + 1) * p] = X[:T - lag]
    return out


def rolling_predict(X: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    """每REFIT天用过去TRAIN_W天重新训练（剔除目标尚未实现的最后1个样本），预测随后REFIT天"""
    pred = np.full_like(y, np.nan)
    ok = ~np.isnan(X).any(1) & ~np.isnan(y)
    idx = np.arange(len(y))
    for start in range(FIRST_TEST, len(y), REFIT):
        tr = ok & (idx >= start - TRAIN_W) & (idx < start - 1)
        te = ok & (idx >= start) & (idx < start + REFIT)
        pred[te] = make_model(kind).fit(X[tr], y[tr]).predict(X[te])
    return pred


def benchmark(y_hist: np.ndarray, target: str) -> np.ndarray:
    """收益：过去365天均值；波动：过去30天对数RV均值（均只用 t 及以前）"""
    k = 365 if target == "ret" else 30
    return trailing_mean(y_hist, k)


def run(seed: int) -> dict:
    d = simulate(seed)
    f, y = build(d)
    out = {}
    for target in ("ret", "vol"):
        yt = y[target]
        hist = d["r"] if target == "ret" else f["lrv"]
        preds = {"Bench": benchmark(hist, target)}
        for info, cols in INFOSETS.items():
            X = np.column_stack([f[c] for c in cols])
            for kind in ("Ridge", "GBDT"):
                preds[f"{kind}|{info}"] = rolling_predict(X, yt, kind)
            if info != "O":
                preds[f"SeqNN|{info}"] = rolling_predict(windowed(X, SEQ_L), yt, "SeqNN")
        test = (np.arange(len(yt)) >= FIRST_TEST) & ~np.isnan(yt)
        for p in preds.values():
            test &= ~np.isnan(p)
        mse = {k: float(np.mean((yt[test] - p[test]) ** 2)) for k, p in preds.items()}
        out[target] = {"mse": mse, "var": float(np.var(yt[test]))}
        # 滚动窗口稳定性：GBDT 与 Ridge 的 M+O 相对 M 在每个90天窗口的改善率
        idx = np.where(test)[0]
        win = (idx - FIRST_TEST) // REFIT
        for kind in ("Ridge", "GBDT"):
            imps = []
            for w in np.unique(win):
                m = idx[win == w]
                a = np.mean((yt[m] - preds[f"{kind}|M"][m]) ** 2)
                b = np.mean((yt[m] - preds[f"{kind}|M+O"][m]) ** 2)
                imps.append(1 - b / a)
            out[target][f"win_{kind}"] = imps
        # 波动状态分组（按真实持续状态）
        reg = d["regime"][idx + 1]                           # 目标日所处状态
        for kind in ("Ridge", "GBDT"):
            for s in (0, 1):
                m = idx[reg == s]
                a = np.mean((yt[m] - preds[f"{kind}|M"][m]) ** 2)
                b = np.mean((yt[m] - preds[f"{kind}|M+O"][m]) ** 2)
                out[target][f"reg{s}_{kind}"] = 1 - b / a
    # 消融（波动目标，GBDT，M+O）：依次移除一个链上信息组
    yt = y["vol"]
    test = (np.arange(len(yt)) >= FIRST_TEST) & ~np.isnan(yt)
    full_cols = INFOSETS["M+O"]
    pf = rolling_predict(np.column_stack([f[c] for c in full_cols]), yt, "GBDT")
    ok = test & ~np.isnan(pf)
    mse_full = np.mean((yt[ok] - pf[ok]) ** 2)
    abl = {}
    for g in ("activity", "flow", "network"):
        cols = [c for c in full_cols if c not in GROUPS[g]]
        p = rolling_predict(np.column_stack([f[c] for c in cols]), yt, "GBDT")
        abl[g] = float(np.mean((yt[ok] - p[ok]) ** 2) - mse_full)
    cols = [c for c in full_cols if c != "sf"]
    p = rolling_predict(np.column_stack([f[c] for c in cols]), yt, "GBDT")
    abl["sf_only"] = float(np.mean((yt[ok] - p[ok]) ** 2) - mse_full)
    # 分裂增益重要性（最后一次训练的模型）
    X = np.column_stack([f[c] for c in full_cols])
    okx = ~np.isnan(X).any(1) & ~np.isnan(yt)
    tr = okx & (np.arange(len(yt)) >= len(yt) - 1 - TRAIN_W) & (np.arange(len(yt)) < len(yt) - 1)
    mdl = lgb.LGBMRegressor(n_estimators=200, max_depth=3, learning_rate=0.03, min_child_samples=50,
                            subsample=0.8, subsample_freq=1, verbose=-1, random_state=0,
                            importance_type="gain").fit(X[tr], yt[tr])
    gain = mdl.feature_importances_ / mdl.feature_importances_.sum()
    out["ablation"] = {k: v / mse_full for k, v in abl.items()}
    out["gain"] = dict(zip(full_cols, gain.tolist()))
    return out


def main(seeds=range(10)) -> None:
    R = [run(s) for s in seeds]
    S = len(R)
    for target in ("ret", "vol"):
        print(f"\n=== 目标: {'次日收益' if target == 'ret' else '次日对数实现方差'} ===")
        keys = R[0][target]["mse"].keys()
        for k in keys:
            r2 = np.array([1 - r[target]["mse"][k] / r[target]["mse"]["Bench"] for r in R])
            print(f"{k:<12} 相对基准的改善率 {r2.mean():+.4f} (se {r2.std(ddof=1) / np.sqrt(S):.4f})")
        for kind in ("Ridge", "GBDT"):
            dl = np.array([1 - r[target]["mse"][f"{kind}|M+O"] / r[target]["mse"][f"{kind}|M"] for r in R])
            wins = np.concatenate([r[target][f"win_{kind}"] for r in R])
            print(f"  {kind}: M+O 相对 M 改善率 {dl.mean():+.4f} (better {(dl > 0).sum()}/{S}); "
                  f"90天窗口中改善的比例 {np.mean(wins > 0):.2f} (共{len(wins)}个窗口)")
            r0 = np.mean([r[target][f"reg0_{kind}"] for r in R]); r1 = np.mean([r[target][f"reg1_{kind}"] for r in R])
            print(f"     低波动状态改善 {r0:+.4f}  高波动状态改善 {r1:+.4f}")
    print("\n消融（GBDT，波动目标，移除后MSE上升比例）:")
    for g in ("activity", "flow", "network", "sf_only"):
        v = np.array([r["ablation"][g] for r in R])
        print(f"  -{g:<9} {v.mean():+.4f} (se {v.std(ddof=1) / np.sqrt(S):.4f})")
    print("分裂增益重要性（均值）:")
    for c in INFOSETS["M+O"]:
        print(f"  {c:<6} {np.mean([r['gain'][c] for r in R]):.3f}")


if __name__ == "__main__":
    main()
