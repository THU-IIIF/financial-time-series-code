# 第6章正文代码清单
class SimpleAttention(nn.Module):
    def __init__(self, d, d_k):
        super().__init__()
        self.WQ, self.WK, self.WV = nn.Linear(d,d_k,bias=False), nn.Linear(d,d_k,bias=False), nn.Linear(d,d_k,bias=False)
        self.fc = nn.Linear(d_k, 1)
    def forward(self, x, return_attn=False):
        Q, K, V = self.WQ(x), self.WK(x), self.WV(x)
        A = torch.softmax(Q @ K.transpose(-2,-1) / np.sqrt(self.d_k), dim=-1)  # 缩放点积注意力
        out = self.fc((A @ V)[:, -1, :]).squeeze(-1)
        return (out, A) if return_attn else out
