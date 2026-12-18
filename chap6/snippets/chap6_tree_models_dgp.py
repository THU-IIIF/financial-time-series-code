"""
用途：第 5 章决策树/随机森林/XGBoost 滚动预测（第 5 章表；模型集成的输入）。
   依赖：case_features.csv。
设定：每 20 个交易日重训一次；决策树 max_depth=4, min_samples_leaf=20；
   随机森林 n_estimators=200, max_depth=5, min_samples_leaf=10；
   XGBoost n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8,
   colsample_bytree=0.8；三者 random_state=0；树模型不做标准化。
预期复现结果（实测，约 112 秒）：
   历史均值 RMSE 0.015364 / DA 0.4605 / R2_OOS 0.0000；
   Ridge 0.015330 / 0.5430 / 0.0044；决策树 0.015370 / 0.5069 / -0.0008；
   随机森林 0.015309 / 0.5206 / 0.0071；XGBoost 0.015366 / 0.5515 / -0.0002。
   保存 preds_tree.npy / preds_rf.npy / preds_xgb.npy。
"""


import numpy as np
import pandas as pd
import time
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

df = pd.read_csv('case_features.csv')
feature_cols = ['ret_1','mom_5','mom_20','vol_20','vol_60','vol_chg','range_pct','vol_ratio']
X = df[feature_cols].values
y = df['target'].values
N = len(df)
t0 = int(N*0.7)
n_oos = N - t0
print(f"N={N}, t0={t0}, n_oos={n_oos}")

# 为控制计算成本，采用每20个交易日重新训练一次的滚动方式(树/森林/Boosting)
retrain_freq = 20
models_names = ['Tree','RF','XGB']
preds = {m: np.zeros(n_oos) for m in models_names}

start = time.time()
current_models = {}
for i, t in enumerate(range(t0, N)):
    if i % retrain_freq == 0:
        X_train, y_train = X[:t], y[:t]
        current_models['Tree'] = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0).fit(X_train, y_train)
        current_models['RF'] = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=10, random_state=0, n_jobs=-1).fit(X_train, y_train)
        current_models['XGB'] = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.03,
                                                   subsample=0.8, colsample_bytree=0.8, random_state=0).fit(X_train, y_train)
    for m in models_names:
        preds[m][i] = current_models[m].predict(X[t:t+1])[0]

elapsed = time.time() - start
print(f"耗时: {elapsed:.1f}秒 (每{retrain_freq}个交易日重新训练一次)")

y_true = y[t0:]
preds_ridge = np.load('preds_ridge.npy')
preds_hist = np.load('preds_hist_mean.npy')

def report(name, pred):
    rmse = np.sqrt(np.mean((y_true-pred)**2))
    mae = np.mean(np.abs(y_true-pred))
    da = np.mean(np.sign(pred)==np.sign(y_true))
    sse = np.sum((y_true-pred)**2)
    sse_hist = np.sum((y_true-preds_hist)**2)
    r2oos = 1 - sse/sse_hist
    print(f"{name:10s}: RMSE={rmse:.6f}, MAE={mae:.6f}, DA={da:.4f}, R2_OOS={r2oos:.4f}")

report('历史均值', preds_hist)
report('Ridge', preds_ridge)
report('决策树', preds['Tree'])
report('随机森林', preds['RF'])
report('XGBoost', preds['XGB'])

np.save('preds_tree.npy', preds['Tree'])
np.save('preds_rf.npy', preds['RF'])
np.save('preds_xgb.npy', preds['XGB'])
