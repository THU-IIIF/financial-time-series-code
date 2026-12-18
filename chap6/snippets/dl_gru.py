# 第6章正文代码清单
b_z = np.full(d_h, 3.0)   # 更新门偏置初始化为较高数值，类比LSTM的遗忘门偏置技巧
# ...（前向传播，标准GRU公式）
cum = np.ones(d_h)
for k in range(1, T):
    cum = cum * z_gates[T-k+1]      # 沿更新门主路径累乘
