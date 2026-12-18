"""
用途：第 5 章 Ridge 滚动基准（第 5 章表；模型集成的 ridge 输入）。
   依赖：chap6_case_data_dgp.py 生成的 case_features.csv。
设定：8 个特征，t0=int(N*0.7)=1358，样本外 582 天；逐日扩展窗口重训；
   训练集内 StandardScaler；Ridge(alpha=1.0)；历史均值基准为扩展训练均值。
预期复现结果（实测）：Ridge RMSE 0.015330，MAE 0.011510，DA 0.5430，
   历史均值 RMSE 0.015364，DA 0.4605，R^2_OOS = 0.0044。
   保存 preds_ridge.npy / preds_hist_mean.npy / y_true_oos.npy（供集成复用；
   集成脚本使用改名后的 case_preds_*.npy / case_y_true_oos.npy）。
"""


import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('case_features.csv')
feature_cols = ['ret_1','mom_5','mom_20','vol_20','vol_60','vol_chg','range_pct','vol_ratio']
X = df[feature_cols].values
y = df['target'].values
N = len(df)

t0 = int(N*0.7)  # 前70%用于初始训练，后30%做滚动样本外预测
print(f"总样本数 N={N}, 初始训练样本数 t0={t0}, 样本外预测样本数={N-t0}")

# 扩展窗口滚动预测：每一步只用t时刻之前的数据重新拟合Ridge
preds_ridge = np.zeros(N - t0)
preds_hist_mean = np.zeros(N - t0)  # 历史均值基准(用于计算R^2_OOS)

for i, t in enumerate(range(t0, N)):
    X_train, y_train = X[:t], y[:t]
    scaler = StandardScaler().fit(X_train)
    X_train_std = scaler.transform(X_train)
    X_t_std = scaler.transform(X[t:t+1])

    model = Ridge(alpha=1.0).fit(X_train_std, y_train)
    preds_ridge[i] = model.predict(X_t_std)[0]
    preds_hist_mean[i] = y_train.mean()

y_true = y[t0:]

rmse_ridge = np.sqrt(np.mean((y_true - preds_ridge)**2))
rmse_hist = np.sqrt(np.mean((y_true - preds_hist_mean)**2))
mae_ridge = np.mean(np.abs(y_true - preds_ridge))

sse_ridge = np.sum((y_true - preds_ridge)**2)
sse_hist = np.sum((y_true - preds_hist_mean)**2)
R2_oos = 1 - sse_ridge/sse_hist

da_ridge = np.mean(np.sign(preds_ridge) == np.sign(y_true))
da_hist = np.mean(np.sign(preds_hist_mean) == np.sign(y_true))

print(f"\n=== Ridge滚动预测 vs 历史均值基准 ===")
print(f"Ridge  RMSE: {rmse_ridge:.6f}, MAE: {mae_ridge:.6f}, 方向准确率: {da_ridge:.4f}")
print(f"历史均值 RMSE: {rmse_hist:.6f}, 方向准确率: {da_hist:.4f}")
print(f"R^2_OOS (Ridge相对历史均值) = {R2_oos:.4f}")

np.save('preds_ridge.npy', preds_ridge)
np.save('preds_hist_mean.npy', preds_hist_mean)
np.save('y_true_oos.npy', y_true)
print(f"\n预测结果已保存，供后续小节复用")
