# 第6章正文代码清单
J_cumulative = np.eye(d_h)
for k in range(1, T):
    J_t = np.diag(1 - h[T-k+1]**2) @ W_hh    # 单步雅可比矩阵
    J_cumulative = J_t @ J_cumulative         # 雅可比矩阵连乘积
    norm_k = np.linalg.norm(J_cumulative, ord=2)
