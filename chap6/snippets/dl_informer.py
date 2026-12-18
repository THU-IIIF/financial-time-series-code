# 第6章正文代码清单
for L in [50, 100, 200, 400, 800, 1600]:
    x = torch.randn(1, L, d)
    Q, K, V = WQ(x), WK(x), WV(x)
    A = torch.softmax(Q @ K.transpose(-2,-1) / np.sqrt(d_k), dim=-1)  # L x L 矩阵
    # 测量重复200次后的平均单次耗时
