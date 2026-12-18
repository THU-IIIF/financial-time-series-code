"""
用途：第 6 章 LSTM/GRU 案例。
   依赖：case_ohlcv.csv；需要 PyTorch。
设定：序列张量 X_seq (1961, 20, 4)，特征为当期收益、对数成交量变化、
   20 日已实现波动率、日振幅，窗口 L=20；t0=int(N*0.7)=1372，样本外 589 天；
   单层 LSTM/GRU，hidden=16，线性头取末时刻隐状态；Adam lr=0.005，
   80 epochs（最终版；初版 30 epochs/lr 0.01 欠拟合，验证集检查用 150 epochs），
   全量训练集作 batch，梯度裁剪 1.0；每 40 天重训，训练集内标准化；
   每次重训前 torch.manual_seed(0)（另有 np.random.seed(0)）。
预期复现结果（本书）：
   历史均值 RMSE 0.015384，MAE 0.011601，DA 46.18%，R2_OOS 0.0000；
   LSTM RMSE 0.016976，MAE 0.013036，DA 48.73%，R2_OOS -0.2176；
   GRU RMSE 0.016668，MAE 0.012657，DA 50.76%，R2_OOS -0.1739。
注意：需要 PyTorch；种子固定，可复现。
   另：R2_OOS 此处以滚动历史均值为基准（与 chap5 表口径一致）。
"""


import numpy as np
import pandas as pd

df = pd.read_csv('case_ohlcv.csv')
log_ret = df['log_ret'].values
volume = df['volume'].values
n = len(df)

# 构造与第五章案例相同风格的特征：收益率、成交量变化、波动率
feat = pd.DataFrame(index=df.index)
feat['ret_1'] = log_ret
feat['vol_chg'] = pd.Series(np.log(volume)).diff()
feat['vol_20'] = pd.Series(log_ret).rolling(20).std()
feat['range_pct'] = (df['high']-df['low'])/df['close']
feat = feat.dropna().reset_index(drop=True)
feat['target'] = feat['ret_1'].shift(-1)
feat = feat.dropna().reset_index(drop=True)

feature_cols = ['ret_1','vol_chg','vol_20','range_pct']
d = len(feature_cols)
L = 20  # 历史窗口长度

X_raw = feat[feature_cols].values
y_raw = feat['target'].values
N_total = len(feat) - L + 1

X_seq = np.zeros((N_total, L, d), dtype=np.float32)
y_seq = np.zeros(N_total, dtype=np.float32)
for i in range(N_total):
    X_seq[i] = X_raw[i:i+L]
    y_seq[i] = y_raw[i+L-1]

print(f"三维输入张量形状: {X_seq.shape} (N x L x d)")
print(f"标签形状: {y_seq.shape}")
np.save('X_seq.npy', X_seq)
np.save('y_seq.npy', y_seq)


import numpy as np
import torch
import torch.nn as nn
import time

torch.manual_seed(0)
np.random.seed(0)

X_seq = np.load('X_seq.npy')
y_seq = np.load('y_seq.npy')
N, L, d = X_seq.shape
t0 = int(N*0.7)

class RNNModel(nn.Module):
    def __init__(self, cell_type, input_size, hidden_size):
        super().__init__()
        if cell_type == 'LSTM':
            self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        else:
            self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

def train_model(cell_type, X_train, y_train, hidden=16, epochs=80, lr=0.005):
    torch.manual_seed(0)
    model = RNNModel(cell_type, d, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.tensor(X_train), torch.tensor(y_train)
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        pred = model(Xt)
        loss = loss_fn(pred, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model

retrain_freq = 40
n_oos = N - t0
preds = {'LSTM': np.zeros(n_oos), 'GRU': np.zeros(n_oos)}

start = time.time()
current_models = {}
for i, t in enumerate(range(t0, N)):
    if i % retrain_freq == 0:
        X_train, y_train = X_seq[:t], y_seq[:t]
        mu, sd = X_train.reshape(-1,d).mean(0), X_train.reshape(-1,d).std(0)+1e-8
        X_train_std = (X_train - mu) / sd
        for cell in ['LSTM','GRU']:
            current_models[cell] = (train_model(cell, X_train_std, y_train), mu, sd)
    for cell in ['LSTM','GRU']:
        model, mu, sd = current_models[cell]
        model.eval()
        with torch.no_grad():
            x_t_std = (X_seq[t:t+1] - mu) / sd
            preds[cell][i] = model(torch.tensor(x_t_std)).item()

elapsed = time.time() - start
print(f"训练耗时: {elapsed:.1f}秒 (80轮/次,每{retrain_freq}日重训)")

y_true = y_seq[t0:]
hist_pred = np.array([y_seq[:t].mean() for t in range(t0, N)])

def report(name, pred):
    rmse = np.sqrt(np.mean((y_true-pred)**2))
    mae = np.mean(np.abs(y_true-pred))
    da = np.mean(np.sign(pred)==np.sign(y_true))
    sse = np.sum((y_true-pred)**2)
    sse_hist = np.sum((y_true-hist_pred)**2)
    r2oos = 1 - sse/sse_hist
    print(f"{name:10s}: RMSE={rmse:.6f}, MAE={mae:.6f}, DA={da:.4f}, R2_OOS={r2oos:.4f}")

report('历史均值', hist_pred)
report('LSTM', preds['LSTM'])
report('GRU', preds['GRU'])

np.save('preds_lstm.npy', preds['LSTM'])
np.save('preds_gru.npy', preds['GRU'])
np.save('y_true_dl.npy', y_true)
np.save('preds_hist_dl.npy', hist_pred)
