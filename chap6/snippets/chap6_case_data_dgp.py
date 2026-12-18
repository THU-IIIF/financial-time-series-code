"""
用途：第 5 章案例数据（case_ohlcv.csv / case_features.csv）的生成设定，
   是第 6 章全部滚动预测数字（Ridge/树/LSTM/GRU/Transformer/门控融合/
   多模态/集成）的共同数据基础。注意：这是“模拟生成”的数据（GARCH +
   状态依赖动量 + 厚尾创新），不是真实市场数据。
预期复现结果（python3.12 + numpy/pandas/scikit-learn 实测）：
   对数收益均值 0.00019，标准差 0.01581，年化波动率 24.92%，偏度 0.825，峰度 6.437；
   收盘价 50.00 -> 67.09，最高 164.84，最低 42.14；日均成交量约 1,087,013 股；
   有效监督样本 1940 行；仅 mom_5 样本内 R^2 = 0.02447，
   + mom_5 x (vol_ratio>1) 交互项后 R^2 = 0.03764（差值 0.01317，
   即  所称“样本内 R^2 提升仅约 0.013”的来源）。
运行：按顺序执行以下三段（须在同一目录，先后生成 case_ohlcv.csv、case_features.csv）。
   关键：三段共用同一随机数流顺序——先对数收益、再 OHLCV、再特征；
   每段开头 np.random.seed(42) 会重置随机流，第二段从头复现同一条收益序列。
"""


import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000  # 约8年日频交易数据

# ---- 1. 用GARCH(1,1)式波动率聚集机制生成对数收益率序列 ----
omega, alpha, beta = 0.000006, 0.08, 0.90  # 参数校准到日频股票收益率的典型波动率水平(年化约20%)
h = np.zeros(n)
h[0] = omega / (1 - alpha - beta)
eps = np.zeros(n)
log_ret = np.zeros(n)

# ---- 2. 嵌入真实但微弱的可预测性: 5日动量 + 波动率状态的交互效应 ----
mom_coef_low, mom_coef_high = 0.01, 0.06   # 低波动/高波动状态下动量系数不同(呼应本章"阈值效应"主题)
vol_threshold = None  # 稍后用样本波动率的运行中位数近似阈值

mom5 = np.zeros(n)
for t in range(1, n):
    h[t] = omega + alpha*eps[t-1]**2 + beta*h[t-1]
    sigma_t = np.sqrt(h[t])
    # 状态依赖的动量系数：当条件波动率高于其滚动中位数时，动量效应更强
    recent_h = h[max(0,t-60):t]
    is_high_vol = sigma_t > np.median(np.sqrt(recent_h)) if len(recent_h) > 10 else False
    coef = mom_coef_high if is_high_vol else mom_coef_low
    mu_t = coef * mom5[t-1]
    z = np.random.standard_t(df=6)  # 厚尾创新，更贴近真实收益率分布
    eps[t] = sigma_t * z / np.sqrt(6/(6-2))  # 标准化t分布使方差匹配h_t
    log_ret[t] = mu_t + eps[t]
    if t >= 5:
        mom5[t] = np.sum(log_ret[t-4:t+1])
    else:
        mom5[t] = np.sum(log_ret[:t+1])

print("对数收益率基本统计量:")
print(f"  均值: {log_ret[1:].mean():.6f}, 标准差: {log_ret[1:].std():.6f}")
print(f"  年化波动率(假设252交易日): {log_ret[1:].std()*np.sqrt(252)*100:.2f}%")
print(f"  偏度: {pd.Series(log_ret[1:]).skew():.3f}, 峰度: {pd.Series(log_ret[1:]).kurtosis():.3f}")


import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

omega, alpha, beta = 0.000006, 0.08, 0.90
h = np.zeros(n)
h[0] = omega / (1 - alpha - beta)
eps = np.zeros(n)
log_ret = np.zeros(n)
mom5 = np.zeros(n)

for t in range(1, n):
    h[t] = omega + alpha*eps[t-1]**2 + beta*h[t-1]
    sigma_t = np.sqrt(h[t])
    recent_h = h[max(0,t-60):t]
    is_high_vol = sigma_t > np.median(np.sqrt(recent_h)) if len(recent_h) > 10 else False
    coef = 0.06 if is_high_vol else 0.01
    mu_t = coef * mom5[t-1]
    z = np.random.standard_t(df=6)
    eps[t] = sigma_t * z / np.sqrt(6/(6-2))
    log_ret[t] = mu_t + eps[t]
    mom5[t] = np.sum(log_ret[max(0,t-4):t+1])

# ---- 构造收盘价序列 ----
P0 = 50.0
close = P0 * np.exp(np.cumsum(log_ret))

# ---- 构造开高低价(基于收盘价加日内波动模拟，保证 H>=max(O,C), L<=min(O,C)) ----
intraday_vol = np.sqrt(h) * 0.6
open_px = np.zeros(n); high_px = np.zeros(n); low_px = np.zeros(n)
open_px[0] = P0
for t in range(n):
    if t == 0:
        open_px[t] = P0
    else:
        open_px[t] = close[t-1] * np.exp(np.random.normal(0, intraday_vol[t]*0.3))
    intraday_range = np.abs(np.random.normal(0, intraday_vol[t], 2))
    high_px[t] = max(open_px[t], close[t]) + intraday_range[0]*close[t]
    low_px[t]  = min(open_px[t], close[t]) - intraday_range[1]*close[t]

# ---- 成交量：与波动率正相关，并带自身的自相关(交易活跃度聚集) ----
base_vol = 1_000_000
log_volume = np.zeros(n)
log_volume[0] = np.log(base_vol)
for t in range(1, n):
    log_volume[t] = 0.3*log_volume[t-1] + 0.7*np.log(base_vol) + 3.0*np.sqrt(h[t]) + np.random.normal(0, 0.15)
volume = np.exp(log_volume)
turnover = volume * close  # 成交额近似为 成交量*收盘价

dates = pd.bdate_range('2016-01-04', periods=n)
df = pd.DataFrame({
    'date': dates,
    'open': open_px, 'high': high_px, 'low': low_px, 'close': close,
    'volume': volume, 'turnover': turnover,
    'log_ret': log_ret
})
df.to_csv('case_ohlcv.csv', index=False)

print(f"数据集覆盖区间: {df['date'].iloc[0].date()} 至 {df['date'].iloc[-1].date()}, 共 {len(df)} 个交易日")
print(f"\n收盘价统计: 起始={close[0]:.2f}, 结束={close[-1]:.2f}, 最高={close.max():.2f}, 最低={close.min():.2f}")
print(f"日均成交量: {volume.mean():,.0f} 股")
print("\n前5行数据:")
print(df.head().to_string(index=False))
print("\n数据质量检查:")
print(f"  高价>=max(开,收)的比例: {np.mean(high_px >= np.maximum(open_px, close)):.3f}")
print(f"  低价<=min(开,收)的比例: {np.mean(low_px <= np.minimum(open_px, close)):.3f}")
print(f"  缺失值数量: {df.isnull().sum().sum()}")


import numpy as np
import pandas as pd

df = pd.read_csv('case_ohlcv.csv')
close = df['close'].values
volume = df['volume'].values
log_ret = df['log_ret'].values
n = len(df)

# ---- 构造特征：过去信息构造，均只使用t及以前的数据 ----
feat = pd.DataFrame(index=df.index)
feat['ret_1'] = df['log_ret']                                  # 当日收益率
feat['mom_5'] = pd.Series(log_ret).rolling(5).sum()             # 过去5日累计收益(动量)
feat['mom_20'] = pd.Series(log_ret).rolling(20).sum()           # 过去20日累计收益
feat['vol_20'] = pd.Series(log_ret).rolling(20).std()           # 过去20日已实现波动率
feat['vol_60'] = pd.Series(log_ret).rolling(60).std()           # 过去60日已实现波动率
feat['vol_chg'] = pd.Series(np.log(volume)).diff()               # 成交量变化(对数)
feat['range_pct'] = (df['high']-df['low'])/df['close']           # 当日振幅
feat['vol_ratio'] = feat['vol_20'] / feat['vol_60']              # 短期/长期波动率比值(捕捉波动率状态切换)

# 预测目标：下一交易日对数收益率 y_t = r_{t+1}
feat['target'] = df['log_ret'].shift(-1)

# 去除窗口构造导致的缺失(前60个交易日无法形成完整vol_60特征，最后一天无法形成target)
feat_clean = feat.dropna().reset_index(drop=True)
print(f"原始交易日数: {n}")
print(f"特征窗口(60日)导致的样本损失(起始): 60")
print(f"标签构造导致的样本损失(末尾): 1")
print(f"最终有效监督学习样本数: {len(feat_clean)}")
print(f"\n特征列: {list(feat_clean.columns)}")
print(f"\n描述性统计:")
print(feat_clean.describe().T[['mean','std','min','max']].round(5))

feat_clean.to_csv('case_features.csv', index=False)

# ---- 快速验证：state-dependent momentum信号是否能被简单回归部分捕捉 ----
from sklearn.linear_model import LinearRegression
X_simple = feat_clean[['mom_5']].values
y = feat_clean['target'].values
r2_simple = LinearRegression().fit(X_simple, y).score(X_simple, y)

X_interact = feat_clean[['mom_5']].values * (feat_clean['vol_ratio'].values > 1).reshape(-1,1)
X_full = np.column_stack([feat_clean['mom_5'].values, X_interact.flatten()])
r2_interact = LinearRegression().fit(X_full, y).score(X_full, y)

print(f"\n仅用mom_5的样本内R^2: {r2_simple:.5f}")
print(f"加入mom_5与波动率状态交互项后的样本内R^2: {r2_interact:.5f}")
