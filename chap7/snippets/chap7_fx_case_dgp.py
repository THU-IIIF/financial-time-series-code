"""
用途：第 7 章外汇案例（高波动切分与分时段）。
   本文件为最终版，要点：
   (1) trailing_mean 改为 NaN 感知版（原始的 plain-cumsum 版会使含缺失的
       窗口永久传播 NaN，导致季节调整特征全为 NaN、Ridge-SA 训练集 0 行而报错）；
   (2) MLP max_iter=200（本书 MLP-seq 数字 0.636/0.819 来自此设定）；
   (3) Persistence 的 DM 改为 None（基准与自身比较的 DM 为 0/0）；
   (4) _path 中 ridge_sa 改为 ridge_m4；(5) 增加 summarize() 汇总打印。
   另：本文件同时是 chap7_hf_cost_dgp.py 的依赖（提供 CFG、
   simulate_market、trailing_mean）。
设定：EUR/USD 式 5 分钟实现波动率模拟，120 天、每天 288 个窗口；
   日间 AR(1) 波动水平、慢速持续成分、偶发新闻冲击、单笔信息含量、
   流动性交易；报价笔数 Poisson、单笔规模对数正态、窗口真实方差
   var_bin=0.0003^2*exp(info+content)、RV=var_bin*chi2(10)/10、
   价差含信息含量与流动性；季节模式：东京/伦敦/纽约/13:30 数据发布。
   特征：HAR（rv/rv6/rv48/rv288）、活动（笔数/单笔规模/笔数 6 窗口变化）、
   流动性（价差）、季节调整对应变量、3 阶傅里叶 + 时段哑变量；
   递进组 M1（仅 HAR）-> M2（+活动）-> M3（+流动性）-> M4（+时间）；
   SA 组为季节调整版；序列模型为过去 24 窗口展开 + 时间特征。
   滚动：过去 60 天训练，每 5 天重训，测试最后 40 天，5 个种子；
   预测步长 h=1（5 分钟）与 h=12（1 小时）。
   模型：Ridge(alpha=1.0)；LightGBM(n_estimators=300, max_depth=5,
   num_leaves=31, learning_rate=0.05, min_child_samples=100, subsample=0.8,
   subsample_freq=1, colsample_bytree=0.8, random_state=0)；
   MLP(hidden (64,32), alpha=1e-3, lr_init=1e-3, max_iter=200,
   early_stopping, random_state=0)。
预期复现结果（实测，5 种子，scikit-learn 1.7.2，约 28 分钟）：
   h=1：持续性 RMSE 0.699；滚动均值 0.682（+2.5%，DM -2.4）；
     Ridge-M1 0.583（+16.6%，-32.5）；M2 0.566（+19.0%，-34.5）；
     M3 0.556（+20.5%，-35.8）；M4 0.551（+21.2%，-36.5）；
     Ridge-SA 0.564（+19.4%，-32.7）；LGBM-M4 0.557（+20.4%，-34.5）；
     MLP-seq 0.636（+9.1%，-12.9）。
   h=12：持续性 0.914；滚动均值 0.804（+12.0%，-12.6）；
     M1 0.747（+18.3%，-24.9）；M2 0.745（+18.6%，-25.4）；
     M3 0.744（+18.6%，-25.3）；M4 0.716（+21.7%，-26.2）；
     SA 0.730（+20.2%，-23.6）；LGBM 0.733（+19.9%，-22.0）；
     MLP-seq 0.819（+10.4%，-10.8）。
   高波动切分：h=1 M1 高波动 0.8011 vs 持续性 0.7837；M3 高波动 0.7367，
     正常状态比 M1 低 0.0224；h=12 M4 高波动 1.1352 vs M3 1.2126、
     持续性 1.1734。
   分时段：h=1 M4 亚洲 0.5523、欧洲 0.5451、欧美重叠 0.5530、北美 0.5527；
     h=12 重叠时段 M1 0.7635、M4 0.7260。
   与本书  一致。运行结果写入 fx_case_results.json。
"""
from __future__ import annotations


"""
第7章 外汇市场预测实战：EUR/USD式5分钟实现波动率预测

流程：模拟数据 -> 特征构造（仅用 t 时刻及以前信息）-> 滚动训练 -> 样本外预测 -> 评价
说明：本书中不附带逐笔外汇数据，本脚本生成一个明确标注为模拟的24小时外汇市场，
      其中日内季节性、信息驱动的交易活动、价差与多尺度波动持续性均写在生成机制中。
运行：python ch7_fx_case_experiment.py      （约数分钟，结果写入 fx_case_results.json）
依赖：numpy, scikit-learn, lightgbm
"""

import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 0. 实验参数
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    bins_per_day: int = 288        # 5分钟窗口，24小时（GMT）
    n_days: int = 120              # 交易日数（约半年，外汇仅计工作日）
    sub_returns: int = 10          # 每个窗口内的30秒中间价收益个数
    season_window: int = 20        # 日内季节基准的滚动天数（不含当日）
    train_days: int = 60           # 滚动训练窗口（天）
    test_days: int = 40            # 样本外测试天数（最后40天）
    refit_every: int = 5           # 每5个交易日重新训练
    seq_len: int = 24              # 序列输入长度 L=24（2小时）
    horizons: tuple = (1, 12)      # 预测步长：5分钟、1小时


CFG = Config()
HOURS = (np.arange(CFG.bins_per_day) + 0.5) * 24 / CFG.bins_per_day   # 窗口中点GMT时刻


# ---------------------------------------------------------------------------
# 1. 模拟数据
# ---------------------------------------------------------------------------
def _bump(x: np.ndarray, center: float, width: float) -> np.ndarray:
    d = (x - center + 12) % 24 - 12                   # 24小时周期上的距离
    return np.exp(-0.5 * (d / width) ** 2)


def seasonal_log_pattern(x: np.ndarray) -> np.ndarray:
    """东京、伦敦、纽约（与伦敦重叠）会话与GMT 13:30数据发布，均值归一到0"""
    s = (0.40 + 0.35 * _bump(x, 2.0, 2.5) + 0.9 * _bump(x, 8.5, 1.8)
         + 1.2 * _bump(x, 14.5, 2.2) + 0.8 * _bump(x, 13.6, 0.15))
    s = np.log(s)
    return s - s.mean()


def ar1(n: int, phi: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros(n)
    eps = rng.normal(scale=sd, size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def simulate_market(seed: int, cfg: Config = CFG) -> dict[str, np.ndarray]:
    """返回按时间顺序排列的5分钟窗口数据（长度 n_days*bins_per_day）"""
    rng = np.random.default_rng(seed)
    M, D = cfg.bins_per_day, cfg.n_days
    T = M * D
    daily = np.repeat(ar1(D, 0.9, 0.25 * np.sqrt(1 - 0.81), rng), M)    # 日间波动水平
    slow = ar1(T, 0.995, 0.03, rng)                                      # 数小时尺度持续成分
    news = (rng.random(T) < 0.002) * rng.uniform(1.0, 2.0, T)            # 偶发新闻冲击
    fast = np.zeros(T)                                                   # 分钟尺度成分（含新闻衰减）
    e_fast = rng.normal(scale=0.2, size=T)
    for t in range(1, T):
        fast[t] = 0.9 * fast[t - 1] + e_fast[t] + news[t]
    content = ar1(T, 0.98, 0.05, rng) + 0.4 * (news > 0)                 # 单笔交易的信息含量
    liquidity = ar1(T, 0.95, 0.10, rng)                                  # 与信息无关的流动性交易
    info = daily + np.tile(seasonal_log_pattern(HOURS), D) + slow + fast

    n_quotes = rng.poisson(40 * np.exp(0.8 * info + liquidity))          # 报价/成交笔数
    size = np.exp(ar1(T, 0.95, 0.10, rng) + 0.2 * rng.normal(size=T))    # 平均单笔规模
    var_bin = 0.0003 ** 2 * np.exp(info + content)                       # 窗口真实方差
    rv = var_bin * rng.chisquare(cfg.sub_returns, T) / cfg.sub_returns   # 由30秒收益计算的实现方差
    spread = 0.8e-4 * np.exp(0.4 * (content + 0.5 * fast) - 0.3 * liquidity
                             + 0.1 * rng.normal(size=T))                 # 相对买卖价差
    n_safe = np.maximum(n_quotes, 1)
    return {"rv": rv, "n": n_safe.astype(float), "volume": n_safe * size,
            "duration": 300.0 / n_safe, "spread": spread}


# ---------------------------------------------------------------------------
# 2. 特征构造（严格只用 t 时刻及以前的信息）
# ---------------------------------------------------------------------------
def rolling_seasonal(x: np.ndarray, cfg: Config = CFG) -> np.ndarray:
    """第d日的季节基准 = 前 season_window 日同一日内位置的均值（不含当日）"""
    M, D, W = cfg.bins_per_day, cfg.n_days, cfg.season_window
    X = x.reshape(D, M)
    base = np.full((D, M), np.nan)
    for d in range(W, D):
        base[d] = X[d - W:d].mean(axis=0)
    return base.ravel()


def trailing_mean(x: np.ndarray, k: int) -> np.ndarray:
    """过去 k 个窗口（含当前）的均值；窗口内有缺失或不足 k 个时为 NaN"""
    miss = np.isnan(x)
    c = np.cumsum(np.insert(np.where(miss, 0.0, x), 0, 0.0))
    m = np.cumsum(np.insert(miss.astype(int), 0, 0))
    out = np.full_like(x, np.nan)
    out[k - 1:] = (c[k:] - c[:-k]) / k
    out[k - 1:][(m[k:] - m[:-k]) > 0] = np.nan
    return out


def shift_forward(x: np.ndarray, h: int) -> np.ndarray:
    """返回 x_{t+h}（末尾补 NaN），只用于构造预测目标或目标时刻的已知日历信息"""
    return np.r_[x[h:], np.full(h, np.nan)]


def time_features(hours: np.ndarray) -> dict[str, np.ndarray]:
    """3阶傅里叶编码 + 交易时段哑变量（GMT）"""
    f = {}
    for j in (1, 2, 3):
        f[f"sin{j}"] = np.sin(2 * np.pi * j * hours / 24)
        f[f"cos{j}"] = np.cos(2 * np.pi * j * hours / 24)
    f["asia"] = ((hours >= 0) & (hours < 7)).astype(float)
    f["europe"] = ((hours >= 7) & (hours < 12)).astype(float)
    f["overlap"] = ((hours >= 12) & (hours < 16)).astype(float)
    f["america"] = ((hours >= 16) & (hours < 21)).astype(float)
    return f


def build_dataset(data: dict[str, np.ndarray], h: int, cfg: Config = CFG) -> dict:
    log = {k: np.log(v) for k, v in data.items()}
    T = len(data["rv"])
    s_rv = rolling_seasonal(log["rv"])
    feats = {
        # 波动状态（原始尺度的HAR：5分钟、30分钟、4小时、1天）
        "rv": log["rv"], "rv6": trailing_mean(log["rv"], 6),
        "rv48": trailing_mean(log["rv"], 48), "rv288": trailing_mean(log["rv"], 288),
        # 交易活动：笔数、单笔规模、30分钟内笔数变化（平均持续期 = 300/N，与笔数完全共线，不重复放入）
        "n": log["n"], "size": log["volume"] - log["n"],
        "dn6": log["n"] - trailing_mean(log["n"], 6),
        # 流动性
        "spread": log["spread"],
        # 季节调整后的对应变量
        "rv_sa": log["rv"] - s_rv,
    }
    feats["rv6_sa"] = trailing_mean(feats["rv_sa"], 6)
    feats["rv48_sa"] = trailing_mean(feats["rv_sa"], 48)
    feats["rv288_sa"] = trailing_mean(feats["rv_sa"], 288)
    feats["n_sa"] = log["n"] - rolling_seasonal(log["n"])
    feats["spread_sa"] = log["spread"] - rolling_seasonal(log["spread"])
    # 目标窗口的日历时刻在 t 时刻已知，因此时间特征取目标时刻
    target_hours = np.tile(HOURS, cfg.n_days)[(np.arange(T) + h) % T]
    feats.update(time_features(target_hours))
    return {
        "feats": feats,
        "y": shift_forward(log["rv"], h),                 # 预测目标：t+h 窗口的对数RV
        "season_target": shift_forward(s_rv, h),          # 目标窗口的季节基准（由过去数据估计）
        "target_hours": target_hours,
        "day": np.arange(T) // cfg.bins_per_day,
    }


GROUPS = {
    "RV": ["rv", "rv6", "rv48", "rv288"],
    "Activity": ["n", "size", "dn6"],
    "Liquidity": ["spread"],
    "Time": ["sin1", "cos1", "sin2", "cos2", "sin3", "cos3", "asia", "europe", "overlap", "america"],
}
NESTED = {                                           # 递进式特征组 M1 -> M4
    "M1": GROUPS["RV"],
    "M2": GROUPS["RV"] + GROUPS["Activity"],
    "M3": GROUPS["RV"] + GROUPS["Activity"] + GROUPS["Liquidity"],
    "M4": GROUPS["RV"] + GROUPS["Activity"] + GROUPS["Liquidity"] + GROUPS["Time"],
}
SA_COLS = ["rv_sa", "rv6_sa", "rv48_sa", "rv288_sa", "n_sa", "size", "dn6", "spread_sa"]
SEQ_VARS = ["rv", "n", "size", "spread"]


def windowed(feats: dict[str, np.ndarray], cols: list[str], L: int) -> np.ndarray:
    """按式(window_flatten)把过去 L 个窗口的变量展开为一行"""
    base = np.column_stack([feats[c] for c in cols])
    T, p = base.shape
    out = np.full((T, L * p), np.nan)
    for lag in range(L):                             # lag=0 为当前窗口
        out[lag:, lag * p:(lag + 1) * p] = base[:T - lag]
    return out


# ---------------------------------------------------------------------------
# 3. 模型与滚动训练
# ---------------------------------------------------------------------------
def make_model(kind: str):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "lgbm":
        return lgb.LGBMRegressor(n_estimators=300, max_depth=5, num_leaves=31, learning_rate=0.05,
                                 min_child_samples=100, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, verbose=-1, random_state=0)
    if kind == "mlp":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                            learning_rate_init=1e-3, max_iter=200,
                                                            early_stopping=True, random_state=0))
    raise ValueError(kind)


def rolling_forecast(X: np.ndarray, y: np.ndarray, day: np.ndarray, h: int, kind: str,
                     offset: np.ndarray | None = None, cfg: Config = CFG) -> np.ndarray:
    """滚动窗口训练：每 refit_every 天用过去 train_days 天重新估计，只预测随后的测试日。
    训练样本的目标 y_{t+h} 必须在预测起点之前已经实现，因此剔除训练窗口最后 h 个样本。"""
    offset = np.zeros_like(y) if offset is None else offset
    target = y - offset
    pred = np.full_like(y, np.nan)
    first_test = cfg.n_days - cfg.test_days
    valid = ~np.isnan(X).any(axis=1) & ~np.isnan(target)
    for start in range(first_test, cfg.n_days, cfg.refit_every):
        t0 = start * cfg.bins_per_day                # 本轮第一个预测时点
        tr = valid & (day >= start - cfg.train_days) & (np.arange(len(y)) < t0 - h)
        te = valid & (day >= start) & (day < start + cfg.refit_every)
        model = make_model(kind).fit(X[tr], target[tr])
        pred[te] = model.predict(X[te]) + offset[te]
    return pred


# ---------------------------------------------------------------------------
# 4. 评价指标
# ---------------------------------------------------------------------------
def newey_west_var(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / n
    return v / n


def dm_stat(loss_model: np.ndarray, loss_bench: np.ndarray, lags: int) -> float:
    """Diebold-Mariano统计量（Newey-West方差）；负值表示模型损失更小"""
    d = loss_model - loss_bench
    return d.mean() / np.sqrt(newey_west_var(d, lags))


def evaluate(y: np.ndarray, pred: np.ndarray, bench: np.ndarray, h: int) -> dict[str, float]:
    e, eb = y - pred, y - bench
    rmse, rmse_b = np.sqrt(np.mean(e ** 2)), np.sqrt(np.mean(eb ** 2))
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(rmse),
            "improve": float(1 - rmse / rmse_b),
            "DM": float(dm_stat(e ** 2, eb ** 2, lags=max(h, 12)))}


# ---------------------------------------------------------------------------
# 5. 主流程
# ---------------------------------------------------------------------------
def run_one(seed: int, h: int) -> dict:
    data = simulate_market(seed)
    ds = build_dataset(data, h)
    f, y, day = ds["feats"], ds["y"], ds["day"]
    preds = {
        "Persistence": f["rv"].copy(),                          # \hat y_{t+h} = ln RV_t
        "RollingMean": trailing_mean(f["rv"], CFG.seq_len),     # 过去24个窗口平均
    }
    for name, cols in NESTED.items():
        X = np.column_stack([f[c] for c in cols])
        preds[f"Ridge-{name}"] = rolling_forecast(X, y, day, h, "ridge")
    X_sa = np.column_stack([f[c] for c in SA_COLS])
    preds["Ridge-SA"] = rolling_forecast(X_sa, y, day, h, "ridge", offset=ds["season_target"])
    X4 = np.column_stack([f[c] for c in NESTED["M4"]])
    preds["LGBM-M4"] = rolling_forecast(X4, y, day, h, "lgbm")
    X_seq = np.column_stack([windowed(f, SEQ_VARS, CFG.seq_len)] + [f[c] for c in GROUPS["Time"]])
    preds["MLP-seq"] = rolling_forecast(X_seq, y, day, h, "mlp")

    test = (day >= CFG.n_days - CFG.test_days) & ~np.isnan(y)
    for p in preds.values():
        test &= ~np.isnan(p)
    bench = preds["Persistence"]
    res = {name: evaluate(y[test], p[test], bench[test], h)
           for name, p in preds.items() if name != "Persistence"}
    e_b = y[test] - bench[test]
    res["Persistence"] = {"MAE": float(np.mean(np.abs(e_b))), "RMSE": float(np.sqrt(np.mean(e_b ** 2))),
                          "improve": 0.0, "DM": None}

    # 分交易时段与高波动状态的RMSE
    hours = ds["target_hours"][test]
    sessions = {"亚洲": hours < 7, "欧洲": (hours >= 7) & (hours < 12),
                "欧美重叠": (hours >= 12) & (hours < 16), "北美及其他": hours >= 16}
    q90 = np.quantile(y[(day < CFG.n_days - CFG.test_days) & ~np.isnan(y)], 0.9)
    high = y[test] > q90
    for name in ("Persistence", "Ridge-M1", "Ridge-M3", "Ridge-M4", "Ridge-SA", "LGBM-M4"):
        e = y[test] - preds[name][test]
        res[name]["by_session"] = {k: float(np.sqrt(np.mean(e[m] ** 2))) for k, m in sessions.items()}
        res[name]["RMSE_high"] = float(np.sqrt(np.mean(e[high] ** 2)))
        res[name]["RMSE_normal"] = float(np.sqrt(np.mean(e[~high] ** 2)))
    if seed == 0:   # 保存一个测试日的路径用于作图
        d0 = CFG.n_days - 5
        idx = np.where(day == d0)[0]
        res["_path"] = {"hours": HOURS.tolist(), "actual": y[idx].tolist(),
                        "persistence": bench[idx].tolist(), "ridge_m4": preds["Ridge-M4"][idx].tolist(),
                        "lgbm": preds["LGBM-M4"][idx].tolist()}
    res["_n_test"] = int(test.sum())
    return res


MODEL_ORDER = ["Persistence", "RollingMean", "Ridge-M1", "Ridge-M2", "Ridge-M3", "Ridge-M4",
               "Ridge-SA", "LGBM-M4", "MLP-seq"]


def summarize(results: dict) -> None:
    """打印各随机种子的均值：RMSE、相对持续性基准的改善率、DM统计量"""
    for h, runs in results.items():
        print(f"\n预测步长 h={h}（{len(runs)}个随机种子，每个测试样本 {runs[0]['_n_test']} 个）")
        print(f"{'模型':<12}{'RMSE':>8}{'改善率':>9}{'DM':>9}")
        for m in MODEL_ORDER:
            rmse = np.mean([r[m]["RMSE"] for r in runs])
            imp = np.mean([r[m]["improve"] for r in runs])
            dm = [r[m]["DM"] for r in runs if r[m]["DM"] is not None]
            dm_txt = f"{np.mean(dm):9.1f}" if dm else f"{'--':>9}"
            print(f"{m:<12}{rmse:8.3f}{imp:9.1%}{dm_txt}")


def main(seeds=range(5)) -> None:
    out = {}
    for h in CFG.horizons:
        out[str(h)] = [run_one(s, h) for s in seeds]
    with open("fx_case_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    summarize(out)


if __name__ == "__main__":
    main()
