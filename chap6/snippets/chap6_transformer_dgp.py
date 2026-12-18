"""
用途：第 6 章 Transformer 案例。
   依赖：X_seq.npy / y_seq.npy（由 chap6_lstm_gru_dgp.py 第一段生成）；
   以及 LSTM/GRU 最终版保存的 preds_lstm.npy / preds_gru.npy /
   preds_hist_dl.npy / y_true_dl.npy（本段末尾对照表用）；需要 PyTorch。
设定：SimpleTransformer：d_model=16，nhead=2，1 层，dim_ff=32，dropout=0.1，
   学习位置编码 randn(1,200,16)*0.02；Adam lr=0.001，120 epochs（最终版），
   梯度裁剪 1.0；每 40 天重训，训练集内标准化；每次重训 torch.manual_seed(0)。
预期复现结果（本书）：
   Transformer RMSE 0.020324，DA 47.71%，R2_OOS -0.7454（与 LSTM/GRU 同数据、
   同窗口 t0=1372、589 天样本外、每 40 天重训）。
注意：需要 PyTorch。
"""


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

class SimpleTransformer(nn.Module):
    def __init__(self, d, d_model=16, nhead=2, num_layers=1, dim_ff=32, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(d, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 200, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                     dim_feedforward=dim_ff, dropout=dropout,
                                                     batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
    def forward(self, x):
        L = x.shape[1]
        h = self.input_proj(x) + self.pos_embed[:, :L, :]
        h = self.encoder(h)
        return self.fc(h[:, -1, :]).squeeze(-1)

def train_transformer(X_train, y_train, epochs=120, lr=0.001):
    torch.manual_seed(0)
    model = SimpleTransformer(d)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)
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
preds_transformer = np.zeros(n_oos)

start = time.time()
current_model_info = None
for i, t in enumerate(range(t0, N)):
    if i % retrain_freq == 0:
        X_train, y_train = X_seq[:t], y_seq[:t]
        mu, sd = X_train.reshape(-1,d).mean(0), X_train.reshape(-1,d).std(0)+1e-8
        X_train_std = (X_train - mu) / sd
        model = train_transformer(X_train_std, y_train)
        current_model_info = (model, mu, sd)
    model, mu, sd = current_model_info
    model.eval()
    with torch.no_grad():
        x_t_std = (X_seq[t:t+1] - mu) / sd
        preds_transformer[i] = model(torch.tensor(x_t_std, dtype=torch.float32)).item()

elapsed = time.time() - start
print(f"Transformer训练耗时: {elapsed:.1f}秒 (120轮/次)")

y_true = np.load('y_true_dl.npy')
preds_hist = np.load('preds_hist_dl.npy')
preds_lstm = np.load('preds_lstm.npy')
preds_gru = np.load('preds_gru.npy')

def report(name, pred):
    rmse = np.sqrt(np.mean((y_true-pred)**2))
    mae = np.mean(np.abs(y_true-pred))
    da = np.mean(np.sign(pred)==np.sign(y_true))
    sse = np.sum((y_true-pred)**2)
    sse_hist = np.sum((y_true-preds_hist)**2)
    r2oos = 1 - sse/sse_hist
    print(f"{name:12s}: RMSE={rmse:.6f}, MAE={mae:.6f}, DA={da:.4f}, R2_OOS={r2oos:.4f}")

report('历史均值', preds_hist)
report('LSTM', preds_lstm)
report('GRU', preds_gru)
report('Transformer', preds_transformer)

np.save('preds_transformer.npy', preds_transformer)
