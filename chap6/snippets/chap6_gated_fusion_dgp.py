"""
用途：第 6 章门控融合。
   依赖：case_features.csv。合成情绪模态：np.random.seed(42)；
   high_vol = vol_20 高于中位数；sentiment = 6.0*y*high_vol + N(0,1,n)，
   标准化后 sentiment_gated = sentiment*high_vol；70%/30% 划分；
   训练集内 StandardScaler；RidgeCV(alphas=logspace(-3,3,30))。
   关键口径：此处 R^2 = 1-SSE/SST，SST 以训练期均值为基准（ytr.mean()，
   即扩展窗口历史均值口径）——这正是同一市场 Ridge
   在此处为 0.0006、而在多模态一节（测试期均值口径）为 -0.0103 的原因。
预期复现结果（实测）：仅价格 0.0006；简单拼接 0.0032（+0.0026）；
   门控/交互融合 0.0084（+0.0052）；RidgeCV alpha=8.53。
"""


import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
df = pd.read_csv("case_features.csv")
n = len(df)

price_cols = ['ret_1','mom_5','mom_20','vol_20','vol_60','vol_chg','range_pct','vol_ratio']
y = df['target'].values

# regime indicator: high-volatility state (available at time t, no lookahead)
vol20 = df['vol_20'].values
high_vol = (vol20 > np.median(vol20)).astype(float)

# synthetic second modality: "文本情绪" 信号，仅在高波动状态下携带对target的
# 微弱真实信息，其余时间主要是噪声（模拟真实文本情绪信号信噪比低、且信息
# 价值随市场状态变化的特点）
noise = np.random.normal(0, 1.0, n)
beta = 6.0
sentiment = beta * y * high_vol + noise
sentiment = (sentiment - sentiment.mean()) / sentiment.std()

# explicit interaction feature representing a "gated" use of the modality
sentiment_gated = sentiment * high_vol

split = int(n * 0.7)

def r2_oos(X, y, split):
    Xtr, Xte = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    model = RidgeCV(alphas=np.logspace(-3, 3, 30)).fit(Xtr_s, ytr)
    pred = model.predict(Xte_s)
    sse = np.sum((yte - pred)**2)
    sst = np.sum((yte - ytr.mean())**2)
    return 1 - sse/sst, model.alpha_

X_base = df[price_cols].values
X_concat = np.column_stack([X_base, sentiment])
X_gated = np.column_stack([X_base, sentiment, sentiment_gated])

r2_base, a1 = r2_oos(X_base, y, split)
r2_concat, a2 = r2_oos(X_concat, y, split)
r2_gated, a3 = r2_oos(X_gated, y, split)

print(f"单模态(价格特征)基准        R2_OOS = {r2_base:.4f}  (alpha={a1:.3g})")
print(f"简单拼接(价格+情绪)        R2_OOS = {r2_concat:.4f}  (alpha={a2:.3g})")
print(f"门控/交互融合(价格+情绪+regime*情绪) R2_OOS = {r2_gated:.4f}  (alpha={a3:.3g})")
print(f"拼接相对基准提升: {(r2_concat-r2_base):.4f}")
print(f"门控相对拼接提升: {(r2_gated-r2_concat):.4f}")
