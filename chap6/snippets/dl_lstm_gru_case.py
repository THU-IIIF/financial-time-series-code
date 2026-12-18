# 第6章正文代码清单
class RNNModel(nn.Module):
    def __init__(self, cell_type, input_size, hidden_size):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True) if cell_type=='LSTM' \
                   else nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)   # 取最后时刻隐藏状态，对应s_t=h_t

for i, t in enumerate(range(t0, N)):
    if i % 40 == 0:
        # 仅用训练集估计标准化参数，重新训练LSTM和GRU
        ...
    # 用当前模型预测第t个样本外交易日
