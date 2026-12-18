# 第6章正文代码清单
class MultiHeadAttentionModel(nn.Module):
    def __init__(self, d, d_k, n_heads):
        super().__init__()
        self.WQ = nn.ModuleList([nn.Linear(d,d_k,bias=False) for _ in range(n_heads)])
        self.WK = nn.ModuleList([nn.Linear(d,d_k,bias=False) for _ in range(n_heads)])
        self.WV = nn.ModuleList([nn.Linear(d,d_k,bias=False) for _ in range(n_heads)])
        self.fc = nn.Linear(d_k*n_heads, 1)
    def forward(self, x):
        heads = [torch.softmax(self.WQ[h](x) @ self.WK[h](x).transpose(-2,-1)/np.sqrt(d_k), dim=-1) @ self.WV[h](x)
                  for h in range(len(self.WQ))]
        return self.fc(torch.cat(heads, dim=-1)[:, -1, :]).squeeze(-1)
