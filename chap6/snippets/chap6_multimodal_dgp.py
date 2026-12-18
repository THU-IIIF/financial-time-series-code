"""
用途：第 6 章多模态 M1/M2/M3（“四个 R^2”）。
   依赖：case_features.csv。合成模态：np.random.seed(7)；
   high_vol = vol_20 高于中位数；trend = mom_20 > 0；
   text_signal = 5.0*y*high_vol + N(0,1.0,n)，标准化，text_gated = text*high_vol；
   aux_signal = 3.0*y*trend + N(0,1.2,n)，标准化，aux_gated = aux*trend；
   70%/30% 划分；训练集内 StandardScaler；RidgeCV(alphas=logspace(-3,3,30))。
   关键口径：此处 R^2 以测试期均值为基准（yte.mean()），与门控融合一节不同。
   关键口径说明：本书混合引用了其中两次运行——
   M1/M2/M3 的 -0.0103/-0.0052/-0.0050、状态 RMSE 与 DA（M1 0.541 / M3 0.490）
   来自第三段“逐步预测融合”；而“特征融合 -0.0247”来自第二段门控拼接的 M3。
   三段代码全部收录，段首有注释标明。
预期复现结果（实测）：
   第一段（原始拼接）：M1 -0.0103/0.01538；M2 -0.0221/0.01547；M3 -0.0229/0.01548；
     预测融合 -0.0066/0.01535；特征融合 -0.0229。
   第二段（门控拼接）：M1 -0.0103；M2 -0.0244/0.01549；M3 -0.0247/0.01549；
     预测融合 -0.0050/0.01534；特征融合 -0.0247（本书中数值）。
   第三段（逐步预测融合）：M1 -0.0103/0.01538；M2 -0.0052/0.01534；
     M3 -0.0050/0.01534（本书中数值）；状态 RMSE 高波动 0.01641->0.01633、
     低波动 0.01393->0.01396、趋势 0.01338->0.01333、非趋势 0.01643->0.01640；
     DA M1 0.541，M3 0.490。
"""


import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

np.random.seed(7)
df = pd.read_csv("case_features.csv")
n = len(df)
y = df["target"].values
price_cols = ['ret_1','mom_5','mom_20','vol_20','vol_60','vol_chg','range_pct','vol_ratio']
X_market = df[price_cols].values

vol20 = df['vol_20'].values
high_vol = (vol20 > np.median(vol20)).astype(float)
trend = (df['mom_20'].values > 0).astype(float)   # 趋势市 regime

# 文本模态：仅在高波动状态下携带弱信息，其余为噪声（对应新闻情绪在剧烈行情下更具信息量）
noise1 = np.random.normal(0,1.0,n)
text_signal = 5.0*y*high_vol + noise1
text_signal = (text_signal-text_signal.mean())/text_signal.std()

# 辅助模态（如链上/基本面）：仅在趋势市中携带弱信息，其余为噪声，且信噪比比文本模态更低
noise2 = np.random.normal(0,1.2,n)
aux_signal = 3.0*y*trend + noise2
aux_signal = (aux_signal-aux_signal.mean())/aux_signal.std()

def r2(yhat,y):
    sse=np.sum((y-yhat)**2); sst=np.sum((y-y.mean())**2)
    return 1-sse/sst
def rmse(yhat,y):
    return np.sqrt(np.mean((y-yhat)**2))

split = int(n*0.7)

def fit_eval(X, y, split):
    Xtr,Xte = X[:split], X[split:]
    ytr,yte = y[:split], y[split:]
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=np.logspace(-3,3,30)).fit(sc.transform(Xtr), ytr)
    pred = m.predict(sc.transform(Xte))
    return pred, yte, r2(pred,yte), rmse(pred,yte)

# 逐步增加信息源: M1 market, M2 market+text, M3 market+text+aux (特征融合)
X_M1 = X_market
X_M2 = np.column_stack([X_market, text_signal])
X_M3 = np.column_stack([X_market, text_signal, aux_signal])

p1,yte,r2_1,rmse_1 = fit_eval(X_M1,y,split)
p2,_,r2_2,rmse_2 = fit_eval(X_M2,y,split)
p3,_,r2_3,rmse_3 = fit_eval(X_M3,y,split)
print(f"M1(仅市场)        R2_OOS={r2_1:+.4f}  RMSE={rmse_1:.5f}")
print(f"M2(市场+文本)      R2_OOS={r2_2:+.4f}  RMSE={rmse_2:.5f}")
print(f"M3(市场+文本+辅助) R2_OOS={r2_3:+.4f}  RMSE={rmse_3:.5f}")

# 预测融合: 三个独立单模态模型(market-only, text-only, aux-only)等权组合
p_market,_,_,_ = fit_eval(X_market, y, split)
p_text,_,_,_   = fit_eval(text_signal.reshape(-1,1), y, split)
p_aux,_,_,_    = fit_eval(aux_signal.reshape(-1,1), y, split)
p_predfusion = (p_market+p_text+p_aux)/3
print(f"预测融合(三单模态等权) R2_OOS={r2(p_predfusion,yte):+.4f}  RMSE={rmse(p_predfusion,yte):.5f}")
print(f"特征融合(M3)           R2_OOS={r2_3:+.4f}  RMSE={rmse_3:.5f}")

# 不同市场状态下的融合效果: 按高波动/低波动、趋势/非趋势 对测试集分组比较 M1 vs M3
hv_te = high_vol[split:]
tr_te = trend[split:]
for name, mask in [("高波动期", hv_te==1), ("低波动期", hv_te==0)]:
    print(f"{name}: M1 RMSE={rmse(p1[mask],yte[mask]):.5f}  M3 RMSE={rmse(p3[mask],yte[mask]):.5f}  n={mask.sum()}")
for name, mask in [("趋势期", tr_te==1), ("非趋势期", tr_te==0)]:
    print(f"{name}: M1 RMSE={rmse(p1[mask],yte[mask]):.5f}  M3 RMSE={rmse(p3[mask],yte[mask]):.5f}  n={mask.sum()}")


import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

np.random.seed(7)
df = pd.read_csv("case_features.csv")
n = len(df)
y = df["target"].values
price_cols = ['ret_1','mom_5','mom_20','vol_20','vol_60','vol_chg','range_pct','vol_ratio']
X_market = df[price_cols].values

vol20 = df['vol_20'].values
high_vol = (vol20 > np.median(vol20)).astype(float)
trend = (df['mom_20'].values > 0).astype(float)

noise1 = np.random.normal(0,1.0,n)
text_signal = 5.0*y*high_vol + noise1
text_signal = (text_signal-text_signal.mean())/text_signal.std()
text_gated = text_signal*high_vol   # 门控/交互特征，遵循上一节已验证的做法

noise2 = np.random.normal(0,1.2,n)
aux_signal = 3.0*y*trend + noise2
aux_signal = (aux_signal-aux_signal.mean())/aux_signal.std()
aux_gated = aux_signal*trend

def r2(yhat,y):
    sse=np.sum((y-yhat)**2); sst=np.sum((y-y.mean())**2); return 1-sse/sst
def rmse(yhat,y):
    return np.sqrt(np.mean((y-yhat)**2))

split = int(n*0.7)
def fit_eval(X, y, split):
    Xtr,Xte = X[:split], X[split:]
    ytr,yte = y[:split], y[split:]
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=np.logspace(-3,3,30)).fit(sc.transform(Xtr), ytr)
    pred = m.predict(sc.transform(Xte))
    return pred, yte

# 逐步增加信息源（采用门控/交互特征，而非原始拼接）
X_M1 = X_market
X_M2 = np.column_stack([X_market, text_signal, text_gated])
X_M3 = np.column_stack([X_market, text_signal, text_gated, aux_signal, aux_gated])

p1,yte = fit_eval(X_M1,y,split)
p2,_   = fit_eval(X_M2,y,split)
p3,_   = fit_eval(X_M3,y,split)
print(f"M1(仅市场)            R2_OOS={r2(p1,yte):+.4f}  RMSE={rmse(p1,yte):.5f}")
print(f"M2(+文本,门控)         R2_OOS={r2(p2,yte):+.4f}  RMSE={rmse(p2,yte):.5f}")
print(f"M3(+文本+辅助,均门控)   R2_OOS={r2(p3,yte):+.4f}  RMSE={rmse(p3,yte):.5f}")

# 预测融合对照：三个独立单模态模型（market用全部市场特征；text/aux用其门控特征）等权组合
p_market,_ = fit_eval(X_market, y, split)
p_text,_   = fit_eval(np.column_stack([text_signal,text_gated]), y, split)
p_aux,_    = fit_eval(np.column_stack([aux_signal,aux_gated]), y, split)
p_predfusion = (p_market+p_text+p_aux)/3
print(f"预测融合(三单模态等权)  R2_OOS={r2(p_predfusion,yte):+.4f}  RMSE={rmse(p_predfusion,yte):.5f}")
print(f"特征融合(M3)            R2_OOS={r2(p3,yte):+.4f}  RMSE={rmse(p3,yte):.5f}")

hv_te = high_vol[split:]; tr_te = trend[split:]
for name, mask in [("高波动期", hv_te==1), ("低波动期", hv_te==0)]:
    print(f"{name}: M1 RMSE={rmse(p1[mask],yte[mask]):.5f}  M3 RMSE={rmse(p3[mask],yte[mask]):.5f}  n={mask.sum()}")
for name, mask in [("趋势期", tr_te==1), ("非趋势期", tr_te==0)]:
    print(f"{name}: M1 RMSE={rmse(p1[mask],yte[mask]):.5f}  M3 RMSE={rmse(p3[mask],yte[mask]):.5f}  n={mask.sum()}")


import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

np.random.seed(7)
df = pd.read_csv("case_features.csv")
n = len(df)
y = df["target"].values
price_cols = ['ret_1','mom_5','mom_20','vol_20','vol_60','vol_chg','range_pct','vol_ratio']
X_market = df[price_cols].values
vol20 = df['vol_20'].values
high_vol = (vol20 > np.median(vol20)).astype(float)
trend = (df['mom_20'].values > 0).astype(float)

noise1 = np.random.normal(0,1.0,n)
text_signal = 5.0*y*high_vol + noise1
text_signal = (text_signal-text_signal.mean())/text_signal.std()
text_gated = text_signal*high_vol

noise2 = np.random.normal(0,1.2,n)
aux_signal = 3.0*y*trend + noise2
aux_signal = (aux_signal-aux_signal.mean())/aux_signal.std()
aux_gated = aux_signal*trend

def r2(yhat,y):
    sse=np.sum((y-yhat)**2); sst=np.sum((y-y.mean())**2); return 1-sse/sst
def rmse(yhat,y): return np.sqrt(np.mean((y-yhat)**2))
split = int(n*0.7)
def fit_eval(X, y, split):
    Xtr,Xte = X[:split], X[split:]; ytr,yte = y[:split], y[split:]
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=np.logspace(-3,3,30)).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte)), yte

p_market,yte = fit_eval(X_market, y, split)
p_text,_     = fit_eval(np.column_stack([text_signal,text_gated]), y, split)
p_aux,_      = fit_eval(np.column_stack([aux_signal,aux_gated]), y, split)

P1 = p_market
P2 = (p_market+p_text)/2
P3 = (p_market+p_text+p_aux)/3
for name,p in [("M1(仅市场)",P1), ("M2(市场+文本,预测融合)",P2), ("M3(市场+文本+辅助,预测融合)",P3)]:
    print(f"{name:28s} R2_OOS={r2(p,yte):+.4f}  RMSE={rmse(p,yte):.5f}")

hv_te = high_vol[split:]; tr_te=trend[split:]
for name, mask in [("高波动期", hv_te==1), ("低波动期", hv_te==0)]:
    print(f"{name}: M1 RMSE={rmse(P1[mask],yte[mask]):.5f}  M3 RMSE={rmse(P3[mask],yte[mask]):.5f}  n={mask.sum()}")
for name, mask in [("趋势期", tr_te==1), ("非趋势期", tr_te==0)]:
    print(f"{name}: M1 RMSE={rmse(P1[mask],yte[mask]):.5f}  M3 RMSE={rmse(P3[mask],yte[mask]):.5f}  n={mask.sum()}")

# 方向准确率 DA 也一并算一个真实数字
def da(yhat,y): return np.mean(np.sign(yhat)==np.sign(y))
print(f"\nDA: M1={da(P1,yte):.3f}  M3={da(P3,yte):.3f}")
