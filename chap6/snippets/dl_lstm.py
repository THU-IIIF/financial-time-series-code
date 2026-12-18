# 第6章正文代码清单
b_f = np.full(d_h, 3.0)   # 遗忘门偏置初始化为较高数值
# ...（前向传播，计算各时刻的f_t、c_t、h_t，与标准LSTM公式一致）
cum = np.ones(d_h)
for k in range(1, T):
    cum = cum * f_gates[T-k+1]      # 沿细胞状态主路径累乘遗忘门
    norm_k = np.linalg.norm(cum)
